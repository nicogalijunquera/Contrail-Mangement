from __future__ import annotations

import hmac
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from openap import prop

from analyze_cocip_scenarios import summarize_scenarios
from aircraft_performance import estimate_scenario_fuel
from climate_assessment import assess_climate_scenarios
from era5_download import cds_area_for_flight
from process_flight import process_flight_csv
from trajectory_scenarios import create_altitude_scenarios

BASE = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_WAYPOINTS = 500
MAX_FLIGHT_DURATION_HOURS = 6
MAX_WEATHER_AREA_LONGITUDE_DEGREES = 80.0
MAX_WEATHER_AREA_LATITUDE_DEGREES = 40.0
RUN_TIMEOUT_SECONDS = 600
MAX_PASSWORD_ATTEMPTS = 5


def _globe_html(route: pd.DataFrame, weather: pd.DataFrame) -> str:
    """Build a self-contained, interactive globe with the modelled route data."""
    route_records = route[["longitude", "latitude"]].astype(float).to_dict("records")
    weather_columns = [
        column for column in (
            "longitude", "latitude", "time", "altitude", "air_temperature",
            "rhi", "u_wind", "v_wind", "ef", "sac", "persistent_1",
        ) if column in weather.columns
    ]
    weather_records = weather[weather_columns].replace({np.nan: None}).to_dict("records")
    # JSON embedded in a script block must not be able to terminate that block.
    route_json = json.dumps(route_records).replace("<", "\\u003c")
    weather_json = json.dumps(weather_records).replace("<", "\\u003c")
    center_lat = float(route["latitude"].mean())
    center_lon = float(route["longitude"].mean())
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
html,body,#globe {{ width:100%;height:100%;margin:0;background:#061a30;overflow:hidden; }}
#badge {{position:absolute;z-index:2;left:20px;top:18px;color:#d8e8f1;
font:600 11px/1.5 system-ui,sans-serif;letter-spacing:.14em;text-transform:uppercase;
background:rgba(6,26,48,.72);border:1px solid rgba(113,191,185,.35);
border-radius:9px;padding:9px 12px;backdrop-filter:blur(8px)}}
#badge b {{color:#65d6b5}} #hint {{position:absolute;right:20px;bottom:16px;z-index:2;
font:11px system-ui,sans-serif;color:#9fb3c7;background:rgba(6,26,48,.68);
padding:8px 10px;border-radius:8px}}
</style></head><body><div id="badge">A350 · route &nbsp; <b>ERA5 model weather</b></div>
<div id="hint">Drag to rotate · hover points for waypoint conditions</div><div id="globe"></div>
<script src="https://cdn.jsdelivr.net/npm/globe.gl@2.46.2"></script><script>
const route={route_json}; const weather={weather_json};
const globe=Globe()(document.getElementById('globe'))
 .globeImageUrl('https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-blue-marble.jpg')
 .bumpImageUrl('https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-topology.png')
 .backgroundImageUrl('https://cdn.jsdelivr.net/npm/three-globe/example/img/night-sky.png')
 .showAtmosphere(true).atmosphereColor('#56c9c2').atmosphereAltitude(0.18)
 .width(window.innerWidth).height(window.innerHeight)
 .pathsData([{{coords:route.map(p=>[p.latitude,p.longitude])}}])
 .pathPointLat((p)=>p[0]).pathPointLng((p)=>p[1])
 .pathColor(()=> '#e84557').pathStroke(2.2).pathDashLength(0.12)
 .pathDashGap(0.025).pathDashAnimateTime(4200)
 .pointsData(weather.length?weather:route)
 .pointLat(p=>p.latitude).pointLng(p=>p.longitude)
 .pointColor(p=>Number(p.rhi)>1?'#f0a45e':'#69d3bb')
 .pointRadius(p=>Number(p.rhi)>1?0.24:0.15).pointAltitude(0.012)
 .pointLabel(p=>{{const t=p.time||'Waypoint';const temp=p.air_temperature==null?'n/a':(Number(p.air_temperature)-273.15).toFixed(1)+' °C';const rhi=p.rhi==null?'n/a':(Number(p.rhi)*100).toFixed(0)+' %';const ef=p.ef==null?'n/a':Number(p.ef).toExponential(2)+' J';return '<b>'+t+'</b><br>Temperature: '+temp+'<br>RHi: '+rhi+'<br>CoCiP EF: '+ef;}});
globe.pointOfView({{lat:{center_lat},lng:{center_lon},altitude:2.1}},0);
window.addEventListener('resize',()=>globe.width(window.innerWidth).height(window.innerHeight));
</script></body></html>"""


class CoCiPExecutionError(RuntimeError):
    """A CoCiP subprocess failed with a user-safe diagnostic."""


def validate_uploaded_flight(content: bytes) -> float:
    """Check upload size, waypoint count, and duration before processing."""
    if not content:
        raise ValueError("The uploaded CSV is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("The CSV is larger than the 5 MB upload limit.")

    try:
        preview = pd.read_csv(
            io.BytesIO(content),
            nrows=MAX_WAYPOINTS + 1,
        )
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError("The uploaded file is not a readable CSV.") from exc

    if "UTC time" not in preview.columns:
        raise ValueError("The CSV must include the 'UTC time' column.")
    if len(preview) < 2:
        raise ValueError("The flight must contain at least two waypoints.")
    if len(preview) > MAX_WAYPOINTS:
        raise ValueError(
            f"The flight exceeds the {MAX_WAYPOINTS}-waypoint limit."
        )

    try:
        timestamps = pd.to_numeric(
            preview["UTC time"],
            errors="raise",
        ).to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "The 'UTC time' column must contain Unix timestamps in seconds."
        ) from exc
    if not np.isfinite(timestamps).all():
        raise ValueError("Flight timestamps must be present and finite.")

    duration_hours = float((timestamps.max() - timestamps.min()) / 3600.0)
    if duration_hours > MAX_FLIGHT_DURATION_HOURS:
        raise ValueError(
            "The flight exceeds the "
            f"{MAX_FLIGHT_DURATION_HOURS}-hour duration limit."
        )
    return duration_hours


def validate_weather_area(
    flight_data: pd.DataFrame,
) -> tuple[float, float, float, float]:
    """Reject weather requests larger than the app's public-use limits."""
    area = cds_area_for_flight(flight_data)
    north, west, south, east = area
    if east - west > MAX_WEATHER_AREA_LONGITUDE_DEGREES:
        raise ValueError(
            "The buffered route is wider than the app's "
            f"{MAX_WEATHER_AREA_LONGITUDE_DEGREES:g}-degree weather limit."
        )
    if north - south > MAX_WEATHER_AREA_LATITUDE_DEGREES:
        raise ValueError(
            "The buffered route is taller than the app's "
            f"{MAX_WEATHER_AREA_LATITUDE_DEGREES:g}-degree weather limit."
        )
    return area


def _scenario_summary_for_display(summary: pd.DataFrame) -> pd.DataFrame:
    display = summary.copy()
    offsets = display["altitude_offset_ft"]
    display.insert(
        0,
        "Scenario",
        offsets.map(
            lambda offset: (
                "Baseline"
                if offset == 0
                else f"{'Up' if offset > 0 else 'Down'} {offset:+,.0f} ft"
            )
        ),
    )
    return display.rename(
        columns={
            "altitude_offset_ft": "Altitude offset (ft)",
            "waypoint_count": "Waypoints",
            "total_ef_j": "Total energy forcing (J)",
            "change_from_baseline_pct": "Change vs baseline (%)",
        }
    )[
        [
            "Scenario",
            "Altitude offset (ft)",
            "Waypoints",
            "Total energy forcing (J)",
            "Change vs baseline (%)",
        ]
    ]


def _analysis_availability(
    *,
    flight_validated: bool,
    weather_validated: bool,
    cocip_completed: bool,
) -> list[dict[str, str]]:
    """Describe each analysis capability without collapsing them into a score."""
    return [
        {
            "analysis": "Flight data",
            "status": "Validated" if flight_validated else "Not validated",
            "detail": (
                "Required flight fields and route limits passed validation."
                if flight_validated
                else "Upload a flight file to check required fields and limits."
            ),
        },
        {
            "analysis": "Atmospheric data",
            "status": "Compatible" if weather_validated else "Not checked",
            "detail": (
                "Required ERA5 fields and requested time coverage were accepted."
                if weather_validated
                else "Weather coverage is checked when a model run starts."
            ),
        },
        {
            "analysis": "Contrail model",
            "status": "Completed" if cocip_completed else "Not run",
            "detail": (
                "CoCiP evaluated the baseline and altitude-offset cases."
                if cocip_completed
                else "CoCiP has not been run for this flight."
            ),
        },
        {
            "analysis": "Aircraft performance",
            "status": "Not run",
            "detail": (
                "Fuel and time estimates are not part of this web-app run. "
                "The separate OpenAP workflow requires a supported aircraft "
                "and explicit engine information."
            ),
        },
        {
            "analysis": "Net climate comparison",
            "status": "Unavailable",
            "detail": (
                "CoCiP energy forcing is not combined with additional CO2; "
                "a shared climate metric and time horizon have not been set."
            ),
        },
    ]


def _runtime_secrets() -> tuple[str, str, str] | None:
    try:
        cds = st.secrets["cds"]
        app = st.secrets["app"]
        url = cds["url"]
        key = cds["key"]
        run_password = app["run_password"]
    except (KeyError, StreamlitSecretNotFoundError):
        return None

    if not all(
        isinstance(value, str) and value.strip()
        for value in (url, key, run_password)
    ):
        return None
    return url.strip(), key.strip(), run_password


def _safe_diagnostic(
    text: str,
    *,
    api_key: str,
    temporary_directory: Path,
) -> str:
    result = text.replace(str(temporary_directory), "[temporary run directory]")
    if api_key:
        result = result.replace(api_key, "[redacted]")
    return result[-1600:].strip()


def _run_analysis(
    content: bytes,
    *,
    cds_url: str,
    cds_key: str,
    engine_type: str | None = None,
    climate_horizon_years: int = 100,
) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="a350-contrail-") as temp_name:
        work_dir = Path(temp_name)
        input_path = work_dir / "uploaded-flight.csv"
        output_dir = work_dir / "outputs"
        cache_dir = work_dir / "weather-cache"
        input_path.write_bytes(content)
        output_dir.mkdir()

        clean_path, _, route_plot_path, altitude_plot_path = process_flight_csv(
            input_path,
            output_dir,
            run_name="visitor",
            flight_id="visitor-upload",
            print_summary=False,
        )

        clean_flight = pd.read_csv(clean_path)
        clean_flight["time"] = pd.to_datetime(
            clean_flight["time"],
            utc=True,
            errors="raise",
        )
        validate_weather_area(clean_flight)
        scenarios = create_altitude_scenarios(clean_flight)
        if engine_type:
            scenarios["engine_type"] = engine_type
        scenario_path = work_dir / "visitor-scenarios.csv"
        scenarios.to_csv(scenario_path, index=False)

        environment = os.environ.copy()
        environment["CDSAPI_URL"] = cds_url
        environment["CDSAPI_KEY"] = cds_key
        command = [
            sys.executable,
            str(BASE / "run_cocip.py"),
            "--scenarios",
            "--scenario-csv",
            str(scenario_path),
            "--download-weather",
            "--weather-cache-dir",
            str(cache_dir),
            "--output-dir",
            str(output_dir),
            "--run-name",
            "visitor",
        ]
        completed = subprocess.run(
            command,
            cwd=BASE,
            env=environment,
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT_SECONDS,
            check=False,
        )
        if completed.returncode != 0:
            diagnostic = _safe_diagnostic(
                completed.stderr or completed.stdout or "No diagnostic was returned.",
                api_key=cds_key,
                temporary_directory=work_dir,
            )
            raise CoCiPExecutionError(
                "CoCiP could not complete. Check that the uploaded flight and "
                "ERA5 coverage are valid. Technical detail:\n"
                f"{diagnostic}"
            )

        result_path = output_dir / "visitor_cocip_altitude_scenarios.csv"
        summary_path = output_dir / "visitor_cocip_scenario_summary.txt"
        if not result_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(
                "CoCiP completed without producing its expected result files."
            )

        cocip_results = pd.read_csv(result_path)
        scenario_summary = summarize_scenarios(cocip_results)
        baseline_weather = cocip_results.loc[
            cocip_results["scenario"] == "baseline"
        ]
        weather_columns = [
            column for column in (
                "time", "longitude", "latitude", "altitude", "air_temperature",
                "specific_humidity", "rhi", "u_wind", "v_wind", "ef", "sac",
                "persistent_1",
            ) if column in baseline_weather.columns
        ]
        weather_summary = baseline_weather[weather_columns].copy()
        performance_summary = None
        climate_summary = None
        performance_note = (
            "No engine was explicitly selected; fuel and climate comparison were not run."
        )
        if engine_type:
            try:
                _, performance_summary = estimate_scenario_fuel(
                    pd.read_csv(scenario_path)
                )
                climate_summary = assess_climate_scenarios(
                    scenario_summary,
                    performance_summary,
                    horizon_years=climate_horizon_years,
                )
                performance_note = str(
                    performance_summary["research_quality_notes"].iloc[0]
                )
            except (ValueError, KeyError) as exc:
                performance_note = f"OpenAP/climate comparison unavailable: {exc}"
        summary = summary_path.read_text(encoding="utf-8")
        summary = summary.replace(str(work_dir), "[temporary run directory]")
        summary = summary.replace(cds_key, "[redacted]")
        return {
            "scenario_csv": result_path.read_bytes(),
            "scenario_summary_csv": scenario_summary.to_csv(index=False),
            "performance_summary_csv": (
                performance_summary.to_csv(index=False)
                if performance_summary is not None else None
            ),
            "climate_summary_csv": (
                climate_summary.to_csv(index=False)
                if climate_summary is not None else None
            ),
            "performance_note": performance_note,
            "engine_type": engine_type,
            "climate_horizon_years": climate_horizon_years,
            "route_csv": clean_flight.to_csv(index=False),
            "weather_csv": weather_summary.to_csv(index=False),
            "weather_source": "ERA5 reanalysis",
            "summary": summary,
            "route_plot": route_plot_path.read_bytes(),
            "altitude_plot": altitude_plot_path.read_bytes(),
            "waypoint_count": len(clean_flight),
            "aircraft_type": str(clean_flight["aircraft_type"].iloc[0]),
            "start_utc": clean_flight["time"].min().isoformat(),
            "end_utc": clean_flight["time"].max().isoformat(),
        }


def _show_login(run_password: str) -> None:
    st.subheader("Analysis access")
    if st.session_state.get("login_locked", False):
        st.error("This browser session is locked after too many incorrect attempts.")
        st.stop()

    with st.form("analysis_login"):
        entered_password = st.text_input("Run password", type="password")
        submitted = st.form_submit_button("Unlock analysis")

    if submitted:
        if hmac.compare_digest(entered_password, run_password):
            st.session_state["analysis_authenticated"] = True
            st.rerun()
        attempts = st.session_state.get("login_attempts", 0) + 1
        st.session_state["login_attempts"] = attempts
        if attempts >= MAX_PASSWORD_ATTEMPTS:
            st.session_state["login_locked"] = True
            st.error("Too many incorrect attempts. This browser session is locked.")
            st.stop()
        st.error("That password was not accepted.")

    if not st.session_state.get("analysis_authenticated", False):
        st.stop()


def main() -> None:
    st.set_page_config(
        page_title="Flight Climate Lab",
        page_icon="✈️",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        :root {
            --ink: #172a45;
            --muted: #61738a;
            --navy: #082b54;
            --blue: #164675;
            --green: #16836f;
            --mint: #d8eee5;
            --red: #d6283c;
            --paper: #e9f0ed;
            --line: #d4e0dc;
            --surface: rgba(255,255,255,.88);
        }
        html, body, [data-testid="stAppViewContainer"] { min-height: 100%; }
        .stApp {
            color: var(--ink);
            background-color: var(--paper);
            background-image:
                radial-gradient(ellipse at 8% 18%, rgba(22,131,111,.10), transparent 28%),
                radial-gradient(ellipse at 95% 54%, rgba(8,43,84,.075), transparent 31%),
                linear-gradient(145deg, #eef3f0 0%, #e6eeeb 54%, #f2f5f2 100%);
            background-attachment: fixed;
        }
        [data-testid="stAppViewContainer"], [data-testid="stMain"],
        [data-testid="stMainBlockContainer"] { background: transparent; }
        [data-testid="stHeader"] {
            background: rgba(238,243,240,.82);
            backdrop-filter: blur(12px);
        }
        [data-testid="stToolbar"] { color: var(--navy); }
        section[data-testid="stSidebar"] {
            background:
                radial-gradient(ellipse at 0% 0%, rgba(53,169,139,.22), transparent 42%),
                linear-gradient(180deg, #082b54 0%, #0b345d 58%, #092843 100%);
            border-right: 1px solid rgba(255,255,255,.12);
            box-shadow: 8px 0 28px rgba(8,31,55,.12);
        }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span { color: #e5f0ed; }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a {
            color: #79dfbf;
        }
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: #c5d8d9;
        }
        .block-container {
            max-width: 1420px;
            padding-top: 2rem;
            padding-bottom: 5rem;
        }
        [data-testid="stMainBlockContainer"] > div { gap: 1.15rem; }
        .mission-hero {
            position: relative;
            overflow: hidden;
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 2rem;
            min-height: 240px;
            margin: 0 0 1.8rem 0;
            padding: 2.3rem 2.7rem;
            border: 1px solid rgba(255,255,255,.14);
            border-radius: 22px;
            color: #f7fbff;
            background:
                radial-gradient(ellipse at 82% 15%, rgba(53,169,139,.28), transparent 34%),
                linear-gradient(116deg, #082b54 0%, #164675 72%, #146458 100%);
            box-shadow: 0 18px 42px rgba(17,42,69,.14);
        }
        .mission-hero::after {
            content: "";
            position: absolute;
            width: 420px;
            height: 420px;
            right: 10%;
            top: 38%;
            border: 1px solid rgba(53,169,139,.25);
            border-radius: 50%;
            box-shadow: 0 0 0 38px rgba(53,169,139,.04),
                        0 0 0 78px rgba(53,169,139,.025);
            pointer-events: none;
        }
        .mission-copy, .mission-mark { position: relative; z-index: 1; }
        .mission-kicker {
            margin-bottom: .75rem;
            color: #69d5b7;
            font-size: .72rem;
            font-weight: 750;
            letter-spacing: .16em;
            text-transform: uppercase;
        }
        .mission-title {
            max-width: 760px;
            margin: 0;
            color: #fff;
            font-size: clamp(2rem, 4vw, 3.35rem);
            font-weight: 700;
            letter-spacing: -.045em;
            line-height: 1.05;
        }
        .mission-subtitle {
            max-width: 720px;
            margin: .9rem 0 0 0;
            color: #d5e3ef;
            font-size: 1rem;
            line-height: 1.6;
        }
        .mission-mark {
            flex: 0 0 auto;
            padding: .85rem 1rem;
            border: 1px solid rgba(255,255,255,.2);
            border-radius: 12px;
            color: #d8e8f1;
            background: rgba(5,20,37,.28);
            font-size: .68rem;
            font-weight: 700;
            letter-spacing: .13em;
            line-height: 1.7;
            text-align: right;
            text-transform: uppercase;
        }
        .mission-mark strong { color: #f0b3bb; font-size: 1.05rem; }
        .mission-mark::before { content: ""; display: block; height: 3px; margin-bottom: .65rem; background: var(--red); }
        h2, h3 {
            color: var(--navy);
            letter-spacing: -.025em;
            font-weight: 680;
        }
        [data-testid="stHeading"] h2 {
            display: flex;
            align-items: center;
            gap: .65rem;
            padding-bottom: .55rem;
            border-bottom: 1px solid rgba(8,43,84,.12);
        }
        [data-testid="stHeading"] h2::before {
            content: "";
            display: inline-block;
            width: 4px;
            height: 1.15em;
            border-radius: 4px;
            background: linear-gradient(180deg, var(--red), #ed8a91);
        }
        [data-testid="stCaptionContainer"] p { color: var(--muted); }
        [data-testid="stMarkdownContainer"] a { color: var(--green); }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--line);
            border-radius: 17px;
            background: var(--surface);
            box-shadow: 0 9px 28px rgba(19,47,67,.055);
            backdrop-filter: blur(8px);
        }
        [data-testid="stExpander"] {
            overflow: hidden;
            border: 1px solid var(--line);
            border-radius: 14px;
            background: rgba(255,255,255,.72);
        }
        [data-testid="stExpander"] summary {
            color: var(--navy);
            font-weight: 650;
        }
        [data-testid="stFileUploaderDropzone"] {
            border: 1px dashed #8eafa7;
            border-radius: 16px;
            background: linear-gradient(145deg, rgba(255,255,255,.94), rgba(226,240,234,.84));
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--green);
            background: #f5fbf8;
        }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div {
            border-color: #c5d5d0;
            border-radius: 10px;
            background: rgba(255,255,255,.92);
        }
        [data-baseweb="select"] > div:focus-within,
        [data-baseweb="input"] > div:focus-within,
        [data-baseweb="textarea"] > div:focus-within {
            border-color: var(--green);
            box-shadow: 0 0 0 2px rgba(22,131,111,.13);
        }
        input, textarea { color: var(--ink); }
        [data-testid="stCheckbox"] [data-baseweb="checkbox"] div[aria-checked="true"] {
            background-color: var(--green);
            border-color: var(--green);
        }
        [data-testid="stMetric"] {
            padding: .9rem 1rem;
            border: 1px solid rgba(8,43,84,.09);
            border-radius: 14px;
            background: rgba(255,255,255,.78);
            box-shadow: 0 5px 16px rgba(8,43,84,.035);
        }
        [data-testid="stMetricLabel"] { color: var(--muted); }
        [data-testid="stMetricValue"] { color: var(--navy); }
        [data-testid="stDataFrame"] {
            overflow: hidden;
            border: 1px solid var(--line);
            border-radius: 14px;
            background: rgba(255,255,255,.88);
        }
        .stButton > button, .stDownloadButton > button {
            min-height: 2.6rem;
            border-radius: 10px;
            border: 1px solid #b9cbc5;
            color: var(--navy);
            background: rgba(255,255,255,.84);
            font-weight: 650;
            transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-1px);
            border-color: var(--green);
            color: var(--navy);
            box-shadow: 0 6px 15px rgba(8,43,84,.1);
        }
        .stButton > button[kind="primary"] {
            min-height: 3rem;
            border: 0;
            border-radius: 11px;
            color: #fff;
            background: var(--red);
            font-weight: 750;
            box-shadow: 0 5px 14px rgba(214,40,60,.20);
        }
        .stButton > button[kind="primary"]:hover {
            border: 0;
            color: #fff;
            background: #b71f32;
        }
        [data-testid="stAlert"] {
            border-radius: 13px;
            box-shadow: 0 5px 16px rgba(8,43,84,.045);
        }
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p { line-height: 1.55; }
        [data-testid="stTabs"] [role="tab"] { color: var(--muted); }
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            color: var(--navy);
            border-bottom-color: var(--red);
        }
        @media (max-width: 760px) {
            .mission-hero { min-height: 205px; padding: 1.6rem; }
            .mission-mark { display: none; }
            .block-container { padding-top: 1.2rem; }
        }
        </style>
        <section class="mission-hero">
          <div class="mission-copy">
            <div class="mission-kicker">Aerospace research · Flight climate</div>
            <h1 class="mission-title">Flight Climate Lab</h1>
            <p class="mission-subtitle">Explore how flight paths interact with
            the upper atmosphere. Compare CoCiP research scenarios with clear
            reporting of what the data can—and cannot—tell us.</p>
          </div>
          <div class="mission-mark">Research prototype<br><strong>01 / A350</strong></div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Research use only · Outputs are exploratory and not validated for "
        "operational flight planning."
    )
    st.warning(
        "Only upload flight data you are authorized to share. The file is sent "
        "to the Streamlit host for processing. This app uses temporary files "
        "and does not save uploads to a permanent database, but the hosting "
        "provider operates the server."
    )
    with st.expander("Data handling and analysis limits"):
        st.write(
            f"Uploads are limited to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB, "
            f"{MAX_WAYPOINTS} waypoints, and {MAX_FLIGHT_DURATION_HOURS} "
            "hours. The buffered ERA5 area is limited to "
            f"{MAX_WEATHER_AREA_LONGITUDE_DEGREES:g}° longitude by "
            f"{MAX_WEATHER_AREA_LATITUDE_DEGREES:g}° latitude. The app allows "
            "one run attempt per browser session and stops a run after "
            "10 minutes."
        )

    try:
        secrets = _runtime_secrets()
    except (KeyError, StreamlitSecretNotFoundError):
        secrets = None
    if secrets is None:
        st.error(
            "Analysis is not configured. The site owner must add the CDS "
            "credentials and run password using the host's private Secrets "
            "settings. Never commit these values to GitHub."
        )
        st.stop()

    cds_url, cds_key, run_password = secrets
    _show_login(run_password)

    if st.button("Clear this session's upload and results"):
        for key in (
            "flight_upload",
            "upload_consent",
            "run_result",
        ):
            st.session_state.pop(key, None)
        st.session_state["flight_upload"] = None
        st.rerun()

    st.subheader("Start a flight analysis")
    st.caption(
        "Upload a flight in the documented CSV format. We will validate the "
        "trajectory before requesting weather or running CoCiP."
    )
    uploaded_file = st.file_uploader(
        "Choose one flight CSV",
        type=["csv"],
        key="flight_upload",
        help="Use the documented raw flight CSV format. Maximum size: 5 MB.",
    )
    engine_options: list[str] = []
    if uploaded_file is not None:
        try:
            raw_preview = pd.read_csv(io.BytesIO(uploaded_file.getvalue()), nrows=2)
            aircraft = str(raw_preview["ICAO Aircraft Type"].iloc[0]).strip().upper()
            engine_options = list(prop.aircraft_engine_options(aircraft))
        except (KeyError, IndexError, ValueError, TypeError):
            pass
    engine_choice = st.selectbox(
        "OpenAP engine (optional; required for fuel and climate comparison)",
        ["Not specified"] + engine_options,
        help="Choose an engine explicitly. The app will not infer an engine variant.",
    )
    horizon_years = st.selectbox(
        "Contrail CO₂-equivalence horizon",
        [100, 20],
        format_func=lambda value: f"GWP{value} · {value}-year horizon",
        help="The metric horizon affects the comparison; select the one relevant to your research question.",
    )
    consent = st.checkbox(
        "I am authorized to upload this flight data and understand it will be "
        "processed by the hosted app.",
        key="upload_consent",
    )

    attempted = st.session_state.get("run_attempted", False)
    run_clicked = st.button(
        "Analyse flight",
        type="primary",
        disabled=uploaded_file is None or not consent or attempted,
    )
    if run_clicked and uploaded_file is not None and consent:
        st.session_state["run_attempted"] = True
        try:
            content = uploaded_file.getvalue()
            duration_hours = validate_uploaded_flight(content)
            with st.spinner(
                "Validating the flight, retrieving ERA5 reanalysis, and running CoCiP..."
            ):
                result = _run_analysis(
                    content,
                    cds_url=cds_url,
                    cds_key=cds_key,
                    engine_type=(engine_choice if engine_choice != "Not specified" else None),
                    climate_horizon_years=horizon_years,
                )
            result["duration_hours"] = duration_hours
            st.session_state["run_result"] = result
        except CoCiPExecutionError as exc:
            st.error(str(exc))
        except subprocess.TimeoutExpired:
            st.error(
                "The run exceeded the 10-minute limit. No result was saved."
            )
        except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as exc:
            st.error(f"Could not process this flight: {exc}")

    if attempted and "run_result" not in st.session_state:
        st.info(
            "This browser session has used its one run attempt. Clear the "
            "session upload and results to start a new session."
        )

    result = st.session_state.get("run_result")
    if result is None:
        return

    st.success(
        f"CoCiP completed for {result['waypoint_count']} waypoints "
        f"({result['aircraft_type']})."
    )
    st.write(f"Flight duration: {result['duration_hours']:.2f} hours")
    st.write(
        f"UTC coverage: {result['start_utc']} to {result['end_utc']}"
    )
    st.subheader("Analysis availability")
    st.caption(
        "Capabilities are shown separately so model results, unavailable "
        "analyses, and assumptions remain visible."
    )
    availability = _analysis_availability(
        flight_validated=True,
        weather_validated=True,
        cocip_completed=True,
    )
    if result["performance_summary_csv"] is not None:
        availability[3]["status"] = "Estimated"
        availability[3]["detail"] = (
            f"OpenAP estimates use the selected {result['engine_type']} engine; "
            "see the model limitations below."
        )
    else:
        availability[3]["detail"] = str(result["performance_note"])
    if result["climate_summary_csv"] is not None:
        availability[4]["status"] = "Estimated"
        availability[4]["detail"] = (
            f"Simplified GWP{result['climate_horizon_years']} comparison available "
            "with a stated ERF/RF sensitivity interval."
        )
    else:
        availability[4]["detail"] = (
            "Unavailable until an OpenAP-compatible engine is selected and "
            "the input flight state passes model checks."
        )
    status_columns = st.columns(3)
    for index, item in enumerate(availability):
        with status_columns[index % len(status_columns)]:
            with st.container(border=True):
                st.caption(item["analysis"])
                st.markdown(f"**{item['status']}**")
                st.caption(item["detail"])

    st.subheader("Route globe · atmosphere along track")
    st.caption(
        "The red arc shows the uploaded cruise segment. Waypoint colours "
        "indicate whether CoCiP-sampled relative humidity over ice exceeds "
        "saturation when available. Weather is historical ERA5 reanalysis, "
        "not a live forecast."
    )
    route = pd.read_csv(io.StringIO(result["route_csv"]))
    weather = pd.read_csv(io.StringIO(result["weather_csv"]))
    st.components.v1.html(_globe_html(route, weather), height=620, scrolling=False)
    st.caption(
        f"Weather source: {result['weather_source']} · "
        f"{result['start_utc']} to {result['end_utc']}"
    )
    if not weather.empty and "time" in weather and (
        "air_temperature" in weather or "rhi" in weather
    ):
        weather_plot = pd.DataFrame({
            "time": pd.to_datetime(weather["time"], utc=True, errors="coerce")
        })
        weather_metrics = []
        if "air_temperature" in weather:
            weather_plot["Ambient temperature (°C)"] = pd.to_numeric(
                weather["air_temperature"], errors="coerce"
            ) - 273.15
            weather_metrics.append("Ambient temperature (°C)")
        if "rhi" in weather:
            weather_plot["Relative humidity over ice (%)"] = pd.to_numeric(
                weather["rhi"], errors="coerce"
            ) * 100
            weather_metrics.append("Relative humidity over ice (%)")
        if {"u_wind", "v_wind"}.issubset(weather.columns):
            u_wind = pd.to_numeric(weather["u_wind"], errors="coerce")
            v_wind = pd.to_numeric(weather["v_wind"], errors="coerce")
            weather_plot["Wind speed (m/s)"] = np.hypot(u_wind, v_wind)
            weather_metrics.append("Wind speed (m/s)")
        weather_choice = st.selectbox(
            "Weather layer along the flight",
            weather_metrics,
            help="ERA5 fields interpolated by CoCiP at the baseline waypoints.",
        )
        st.line_chart(
            weather_plot.set_index("time")[[weather_choice]],
            color=["#16836f"],
            height=250,
        )
        if "rhi" in weather:
            rhi_values = pd.to_numeric(weather["rhi"], errors="coerce")
            issr_count = int((rhi_values > 1.0).sum())
            st.caption(
                f"CoCiP-sampled RHi exceeds 100% at {issr_count} of "
                f"{rhi_values.notna().sum()} non-missing baseline waypoints. "
                "This is a waypoint sample, not a continuous atmospheric cross-section."
            )
    else:
        st.info(
            "This CoCiP output did not include interpolated temperature or "
            "humidity columns, so the weather layer is unavailable for this run."
        )
    with st.expander("Flight altitude profile"):
        st.image(result["altitude_plot"], caption="Uploaded flight altitude")

    st.subheader("Altitude scenario comparison")
    st.write(
        "Compare total CoCiP energy forcing for the baseline with four "
        "fixed-altitude-offset scenarios. The percentage is relative to the "
        "baseline result."
    )
    st.caption(
        "Fixed cruise offsets retain the observed timestamps and horizontal "
        "track. They do not represent transition fuel or operational feasibility."
    )
    scenario_summary = _scenario_summary_for_display(
        pd.read_csv(io.StringIO(result["scenario_summary_csv"]))
    )
    chart_data = scenario_summary.set_index("Scenario")[
        ["Total energy forcing (J)"]
    ]
    st.bar_chart(chart_data, horizontal=True)
    st.dataframe(
        scenario_summary,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Altitude offset (ft)": st.column_config.NumberColumn(format="%+.0f"),
            "Waypoints": st.column_config.NumberColumn(format="%d"),
            "Total energy forcing (J)": st.column_config.NumberColumn(
                format="%.4g"
            ),
            "Change vs baseline (%)": st.column_config.NumberColumn(
                format="%+.2f%%"
            ),
        },
    )
    if result["climate_summary_csv"] is not None:
        climate = pd.read_csv(io.StringIO(result["climate_summary_csv"]))
        st.subheader("Fuel and climate comparison")
        st.caption(
            f"OpenAP estimates for the explicitly selected {result['engine_type']} "
            f"engine are compared with CoCiP EF using a simplified GWP{result['climate_horizon_years']} "
            "energy-forcing method. Positive net CO₂e change indicates a worse "
            "combined estimate. ERF/RF sensitivity does not include weather, "
            "model or aircraft uncertainty."
        )
        climate_display = climate.rename(columns={
            "scenario": "Scenario",
            "additional_fuel_kg": "Additional fuel (kg)",
            "additional_combustion_co2_kg": "Additional combustion CO₂ (kg)",
            "avoided_contrail_co2e_kg_central": "Avoided contrail CO₂e, central (kg)",
            "net_co2e_change_kg_central": "Net CO₂e change, central (kg)",
            "net_co2e_change_kg_low": "Net CO₂e lower bound (kg)",
            "net_co2e_change_kg_high": "Net CO₂e upper bound (kg)",
        })[[
            "Scenario", "Additional fuel (kg)",
            "Additional combustion CO₂ (kg)",
            "Avoided contrail CO₂e, central (kg)",
            "Net CO₂e change, central (kg)",
            "Net CO₂e lower bound (kg)", "Net CO₂e upper bound (kg)",
        ]]
        st.dataframe(climate_display, hide_index=True, use_container_width=True)
        st.download_button(
            "Download fuel and climate comparison",
            data=result["climate_summary_csv"],
            file_name="fuel_climate_comparison.csv",
            mime="text/csv",
        )
    else:
        st.info(f"Fuel/climate comparison not available: {result['performance_note']}")
    st.caption(f"Aircraft-performance status: {result['performance_note']}")
    st.download_button(
        "Download scenario comparison",
        data=result["scenario_summary_csv"],
        file_name="cocip_scenario_comparison.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download CoCiP waypoint results",
        data=result["scenario_csv"],
        file_name="cocip_altitude_scenarios.csv",
        mime="text/csv",
    )
    with st.expander("CoCiP run summary"):
        st.text(result["summary"])
    with st.expander("Research sources and method"):
        st.markdown("""
        - [Teoh et al. (2024), *Global aviation contrail climate effects from 2019 to 2021*](https://doi.org/10.5194/acp-24-6071-2024) — simplified GWP energy-forcing conversion and ERF/RF sensitivity.
        - [Borella et al. (2024), *The importance of an informed choice of CO₂-equivalence metrics for contrail avoidance*](https://doi.org/10.5194/acp-24-9401-2024) — metric and horizon dependence.
        - [pycontrails CoCiP documentation](https://py.contrails.org/api/pycontrails.models.cocip.Cocip.html) — model implementation and inputs.
        - [ECMWF ERA5 documentation](https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5) — reanalysis provenance.

        This is a simplified research estimate, not a full climate-response simulation or a route recommendation. OpenAP represents a generic performance model; the uploaded route is only a cruise segment. Fuel-derived CO₂ excludes lifecycle emissions and non-CO₂ effects.
        """)


if __name__ == "__main__":
    main()

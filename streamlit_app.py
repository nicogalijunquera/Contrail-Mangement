from __future__ import annotations

import hmac
import html
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from datetime import datetime, time, timedelta, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from openap import prop

from analyze_cocip_scenarios import summarize_scenarios
from aircraft_performance import estimate_scenario_fuel
from climate_assessment import assess_climate_scenarios
from era5_download import cds_area_for_flight
from process_flight import process_flight_csv
from route_explorer import (
    AIRPORTS,
    RouteExplorerError,
    build_route_scenarios,
    run_forecast_scenarios,
)
from trajectory_scenarios import create_altitude_scenarios

BASE = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_WAYPOINTS = 500
MAX_FLIGHT_DURATION_HOURS = 6
MAX_WEATHER_AREA_LONGITUDE_DEGREES = 80.0
MAX_WEATHER_AREA_LATITUDE_DEGREES = 40.0
RUN_TIMEOUT_SECONDS = 600
MAX_PASSWORD_ATTEMPTS = 5
SCENARIO_PALETTE = {
    "baseline": "#082b54",
    "altitude_up_1000_ft": "#16836f",
    "altitude_down_1000_ft": "#e09b33",
    "altitude_up_2000_ft": "#58a7a0",
    "altitude_down_2000_ft": "#d6283c",
}


def _flight_distance_km(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    lat = np.radians(np.asarray(latitude, dtype=float))
    lon = np.radians(np.asarray(longitude, dtype=float))
    dlat, dlon = np.diff(lat), np.diff(lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2
    segments = 2 * 6371.0088 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))
    return np.concatenate(([0.0], np.cumsum(segments)))


def _route_profile_figures(route: pd.DataFrame, scenarios: pd.DataFrame):
    """Return a 2D geographic track and a coloured altitude-option profile."""
    longitude = np.degrees(np.unwrap(np.radians(route["longitude"].to_numpy(float))))
    latitude = route["latitude"].to_numpy(float)
    map_fig, map_ax = plt.subplots(figsize=(8.2, 4.2), facecolor="#f2f6f4")
    map_ax.set_facecolor("#f8fbf9")
    map_ax.plot(longitude, latitude, color="#d6283c", linewidth=2.8, zorder=2)
    map_ax.scatter(longitude[0], latitude[0], s=72, color="#16836f", edgecolor="white", zorder=3, label="Departure")
    map_ax.scatter(longitude[-1], latitude[-1], s=82, color="#082b54", marker="*", edgecolor="white", zorder=3, label="Destination")
    map_ax.annotate("Departure", (longitude[0], latitude[0]), xytext=(7, 8), textcoords="offset points", fontsize=8, color="#172a45")
    map_ax.annotate("Arrival", (longitude[-1], latitude[-1]), xytext=(7, 8), textcoords="offset points", fontsize=8, color="#172a45")
    map_ax.set_xlabel("Longitude (°)", color="#52667a")
    map_ax.set_ylabel("Latitude (°)", color="#52667a")
    map_ax.set_title("Generated great-circle track", loc="left", color="#082b54", fontweight="bold")
    map_ax.grid(color="#b7c9c2", alpha=.5, linewidth=.6)
    map_ax.legend(frameon=False, loc="best", fontsize=8)
    map_fig.tight_layout()

    profile_fig, profile_ax = plt.subplots(figsize=(8.2, 4.2), facecolor="#f2f6f4")
    profile_ax.set_facecolor("#f8fbf9")
    for scenario, frame in scenarios.groupby("scenario", sort=False):
        frame = frame.sort_values("time")
        distance = _flight_distance_km(frame["latitude"], frame["longitude"])
        altitude_ft = frame["altitude"].to_numpy(float) / 0.3048
        offset = int(frame["altitude_offset_ft"].iloc[0])
        label = "Baseline" if offset == 0 else f"{'+' if offset > 0 else '−'}{abs(offset):,} ft"
        profile_ax.plot(
            distance,
            altitude_ft,
            color=SCENARIO_PALETTE.get(scenario, "#61738a"),
            linewidth=2.3 if offset == 0 else 1.8,
            label=label,
        )
    profile_ax.set_xlabel("Distance along generated track (km)", color="#52667a")
    profile_ax.set_ylabel("Cruise altitude (ft)", color="#52667a")
    profile_ax.set_title("Five altitude options", loc="left", color="#082b54", fontweight="bold")
    profile_ax.grid(color="#b7c9c2", alpha=.5, linewidth=.6)
    profile_ax.legend(frameon=False, ncol=2, fontsize=8, loc="best")
    profile_fig.tight_layout()
    return map_fig, profile_fig


def _scenario_bar_figure(
    data: pd.DataFrame,
    *,
    value_column: str,
    title: str,
    xlabel: str,
    low_column: str | None = None,
    high_column: str | None = None,
):
    fig, ax = plt.subplots(figsize=(9.0, 3.7), facecolor="#f2f6f4")
    ax.set_facecolor("#f8fbf9")
    labels = ["Baseline" if value == "baseline" else value.replace("altitude_", "").replace("_ft", " ft").replace("_", " ") for value in data["scenario"]]
    values = data[value_column].to_numpy(float)
    colors = [SCENARIO_PALETTE.get(value, "#61738a") for value in data["scenario"]]
    xerr = None
    if low_column and high_column:
        lows = data[low_column].to_numpy(float)
        highs = data[high_column].to_numpy(float)
        xerr = np.vstack([np.maximum(0, values - lows), np.maximum(0, highs - values)])
    ax.barh(labels, values, color=colors, xerr=xerr, capsize=3, height=.62, alpha=.94)
    ax.axvline(0, color="#41566c", linewidth=1)
    ax.set_title(title, loc="left", color="#082b54", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color="#52667a")
    ax.grid(axis="x", color="#b7c9c2", alpha=.55, linewidth=.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    return fig


def _globe_html(
    route: pd.DataFrame,
    weather: pd.DataFrame,
    weather_source: str = "ERA5 reanalysis",
) -> str:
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
    longitude_radians = np.radians(route["longitude"].astype(float).to_numpy())
    center_lon = float(np.degrees(np.arctan2(
        np.sin(longitude_radians).mean(), np.cos(longitude_radians).mean()
    )))
    weather_label = html.escape(weather_source)
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
html,body {{ width:100%;height:100%;min-height:100%;margin:0;background:#061a30;overflow:hidden; }}
body {{ position:relative; }}
#globe-frame {{ position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
width:min(100vw,100vh,740px);height:min(100vw,100vh,740px);overflow:hidden;
border:1px solid rgba(113,191,185,.26);border-radius:24px;
background:radial-gradient(circle at 50% 50%,#0b2944 0%,#061a30 72%);
box-shadow:0 24px 70px rgba(0,0,0,.32),inset 0 0 50px rgba(76,180,171,.07);}}
#globe {{ width:100%;height:100%; }}
#badge {{position:absolute;z-index:2;left:20px;top:18px;color:#d8e8f1;
font:600 11px/1.5 system-ui,sans-serif;letter-spacing:.14em;text-transform:uppercase;
background:rgba(6,26,48,.72);border:1px solid rgba(113,191,185,.35);
border-radius:9px;padding:9px 12px;backdrop-filter:blur(8px)}}
#badge b {{color:#65d6b5}} #hint {{position:absolute;right:20px;bottom:16px;z-index:2;
font:11px system-ui,sans-serif;color:#9fb3c7;background:rgba(6,26,48,.68);
padding:8px 10px;border-radius:8px}}
#legend {{position:absolute;right:20px;top:50%;transform:translateY(-50%);z-index:2;
display:flex;gap:10px;align-items:stretch;color:#e4edf4;font:11px/1.3 system-ui,sans-serif;
background:rgba(6,26,48,.82);border:1px solid rgba(113,191,185,.28);
border-radius:12px;padding:12px 11px;backdrop-filter:blur(10px)}}
#scale {{width:13px;height:190px;border-radius:8px;
background:linear-gradient(to top,#f4d35e 0%,#ee964b 25%,#f95738 50%,#e848a7 75%,#fff7ed 100%);
box-shadow:0 0 0 1px rgba(255,255,255,.48),0 0 14px rgba(249,87,56,.18)}}
#ticks {{height:190px;display:flex;flex-direction:column;justify-content:space-between;
font-variant-numeric:tabular-nums;color:#e4edf4}}
#legend-title {{writing-mode:vertical-rl;transform:rotate(180deg);font-size:10px;
font-weight:700;letter-spacing:.05em;color:#b9d7d3;margin-right:2px}}
#controls {{position:absolute;right:20px;top:18px;z-index:3;display:flex;gap:8px}}
#reset-view,#fullscreen-view {{border:1px solid rgba(113,191,185,.32);border-radius:9px;padding:8px 11px;
color:#e4edf4;background:rgba(6,26,48,.78);font:600 11px system-ui,sans-serif;
cursor:pointer;backdrop-filter:blur(10px)}}
#reset-view:hover,#fullscreen-view:hover {{background:rgba(22,70,117,.94);border-color:#69d3bb}}
html:fullscreen #globe-frame {{width:min(94vw,92vh,1200px);height:min(94vw,92vh,1200px);border-radius:28px}}
@media(max-width:600px) {{#legend {{right:8px;top:52%;padding:8px 7px}} #scale,#ticks {{height:145px}} #controls {{right:8px;top:66px;flex-direction:column;align-items:flex-end}} #badge {{left:8px;top:8px;font-size:9px;padding:7px 8px}} #hint {{left:8px;right:8px;bottom:8px;text-align:center;font-size:9px}} #globe-frame {{border-radius:18px}}}}
</style></head><body><div id="badge">A350 · route &nbsp; <b>{weather_label}</b></div>
<div id="legend"><span id="legend-title">RHi · %</span><div id="scale"></div><div id="ticks"><span>150</span><span>130</span><span>110</span><span>90</span><span>70</span></div></div>
<div id="controls"><button id="reset-view" type="button">Reset globe view</button><button id="fullscreen-view" type="button" aria-label="Open globe full screen">Expand globe ↗</button></div>
<div id="hint">Drag to rotate · scroll to zoom · hover a waypoint for weather · Esc to exit fullscreen</div>
<div id="globe-frame"><div id="globe"></div></div>
<script src="https://cdn.jsdelivr.net/npm/globe.gl@2.46.2"></script><script>
const route={route_json}; const weather={weather_json};
const colorStops=[[70,[244,211,94]],[90,[238,150,75]],[110,[249,87,56]],[130,[232,72,167]],[150,[255,247,237]]];
function rhiColor(raw){{const value=Number(raw);if(!Number.isFinite(value))return '#91a4b8';
 const pct=Math.max(70,Math.min(150,value*100));let i=0;while(i<colorStops.length-2&&pct>colorStops[i+1][0])i++;
 const [a,ca]=colorStops[i],[b,cb]=colorStops[i+1],f=(pct-a)/(b-a);
 return '#'+ca.map((v,j)=>Math.round(v+(cb[j]-v)*f).toString(16).padStart(2,'0')).join('');}}
const globe=Globe()(document.getElementById('globe'))
 .globeImageUrl('https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-blue-marble.jpg')
 .bumpImageUrl('https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-topology.png')
 .backgroundImageUrl('https://cdn.jsdelivr.net/npm/three-globe/example/img/night-sky.png')
 .showAtmosphere(true).atmosphereColor('#56c9c2').atmosphereAltitude(0.18)
 .width(document.getElementById('globe').clientWidth).height(document.getElementById('globe').clientHeight)
 .pathsData([{{coords:route.map(p=>[p.latitude,p.longitude])}}])
 .pathPointLat((p)=>p[0]).pathPointLng((p)=>p[1])
 .pathColor(()=> '#e84557').pathStroke(2.2).pathDashLength(0.12)
 .pathDashGap(0.025).pathDashAnimateTime(4200)
 .pointsData(weather.length?weather:route)
 .pointLat(p=>p.latitude).pointLng(p=>p.longitude)
 .pointColor(p=>rhiColor(p.rhi))
 .pointRadius(0.22).pointAltitude(0.018)
 .pointLabel(p=>{{const t=p.time||'Waypoint';const temp=p.air_temperature==null?'n/a':(Number(p.air_temperature)-273.15).toFixed(1)+' °C';const rhi=p.rhi==null?'n/a':(Number(p.rhi)*100).toFixed(0)+' %';const ef=p.ef==null?'n/a':Number(p.ef).toExponential(2)+' J';const wind=(p.u_wind==null||p.v_wind==null)?'n/a':Math.hypot(Number(p.u_wind),Number(p.v_wind)).toFixed(1)+' m/s';const persistent=p.persistent_1==null?'n/a':(Number(p.persistent_1)===1?'yes':'no');return '<b>'+t+'</b><br>Temperature: '+temp+'<br>RHi: '+rhi+'<br>Wind: '+wind+'<br>Persistent: '+persistent+'<br>CoCiP EF: '+ef;}});
globe.pointOfView({{lat:{center_lat},lng:{center_lon},altitude:2.1}},0);
const initialView={{lat:{center_lat},lng:{center_lon},altitude:2.1}};
const controls=globe.controls(); controls.enableRotate=true; controls.enableZoom=true;
controls.autoRotate=false;
document.getElementById('reset-view').addEventListener('click',()=>globe.pointOfView(initialView,700));
const globeElement=document.getElementById('globe');
const resizeGlobe=()=>globe.width(globeElement.clientWidth).height(globeElement.clientHeight);
new ResizeObserver(resizeGlobe).observe(globeElement);
window.addEventListener('resize',resizeGlobe);
const fullscreenButton=document.getElementById('fullscreen-view');
fullscreenButton.addEventListener('click',async()=>{{
 try {{ if(document.fullscreenElement) await document.exitFullscreen();
 else await document.documentElement.requestFullscreen(); }}
 catch(error) {{ fullscreenButton.textContent='Use browser fullscreen'; }}
}});
document.addEventListener('fullscreenchange',()=>{{
 fullscreenButton.textContent=document.fullscreenElement?'Exit fullscreen':'Expand globe ↗';
 setTimeout(resizeGlobe,100);
}});
</script></body></html>"""


@st.dialog("Expanded route globe", width="large")
def _show_expanded_globe(route: pd.DataFrame, weather: pd.DataFrame, source: str) -> None:
    """Open the route and weather globe in a larger, focused app view."""
    st.caption("Drag to rotate · scroll to zoom · hover a waypoint for weather. Press Esc to close this view.")
    st.components.v1.html(_globe_html(route, weather, source), height=800, scrolling=False)


def _render_project_information() -> None:
    """Show compact provenance, references, and development acknowledgement."""
    with st.expander("Project, research sources & acknowledgements"):
        st.markdown(
            "**Project author:** Nicolas Gali · MEng Aerospace Engineering, "
            "Brunel University London."
        )
        st.markdown(
            "**Selected research and data sources**\n"
            "- Teoh et al. (2024), [Global aviation contrail climate effects "
            "from 2019 to 2021](https://doi.org/10.5194/acp-24-6071-2024).\n"
            "- Borella et al. (2024), [The importance of an informed choice of "
            "CO2-equivalence metrics for contrail avoidance]"
            "(https://doi.org/10.5194/acp-24-9401-2024).\n"
            "- [pycontrails and CoCiP documentation]"
            "(https://py.contrails.org/), [ERA5 documentation]"
            "(https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5), "
            "and [NOAA GFS access through pycontrails]"
            "(https://py.contrails.org/api/pycontrails.datalib.gfs.GFSForecast.html)."
        )
        st.markdown(
            "**AI use acknowledgement:** Generative AI tools supported software "
            "development, debugging, interface design, and editing. The project "
            "author is responsible for reviewing and validating the code, "
            "analysis, and research claims."
        )


def _render_journey_progress(current_step: int, workflow: str) -> None:
    """Show the current stage in the user's analysis workflow."""
    labels = ["Choose analysis", "Configure", "Compare results"]
    items = []
    for number, label in enumerate(labels, start=1):
        if number < current_step:
            state, marker = "complete", "✓"
        elif number == current_step:
            state, marker = "current", f"0{number}"
        else:
            state, marker = "pending", f"0{number}"
        items.append(
            f'<div class="journey-step {state}"><span>{marker}</span>'
            f'<b>{label}</b></div>'
        )
    mode_label = "Generated route" if workflow == "route" else "Uploaded flight"
    st.markdown(
        '<div class="journey-wrap"><div class="journey-mode">'
        f'{mode_label}</div><div class="journey-chain">'
        + '<i aria-hidden="true"></i>'.join(items)
        + '</div></div>',
        unsafe_allow_html=True,
    )


def _mission_orbit_timings() -> dict[str, tuple[float, float]]:
    """Keep varied decorative orbit speeds and phases stable for this session."""
    timings = st.session_state.get("mission_orbit_timings")
    if timings is None:
        rng = random.SystemRandom()
        timings = {}
        for key, base in (
            ("plane-1", 36), ("plane-2", 44), ("plane-3", 51),
            ("sat-1", 62), ("sat-2", 73), ("sat-3", 81),
        ):
            duration = round(base * rng.uniform(.84, 1.18), 1)
            timings[key] = (duration, round(-rng.random() * duration, 1))
        st.session_state["mission_orbit_timings"] = timings
    return timings


def _mission_orbit_layer(
    side: str,
    timings: dict[str, tuple[float, float]],
) -> str:
    """Return a depth-layer of illustrative aircraft/satellite motion."""
    plane_orbit = f"planeOrbit-{side}"
    satellite_orbit = f"satelliteOrbit-{side}"
    visibility_values = "1;1;0;0;1" if side == "back" else "0;0;1;1;0"
    actor_markup = []
    for kind, pair, css_class, orbit_id in (
        ("plane", "plane-1", "plane-body persistent-flight", plane_orbit),
        ("plane", "plane-2", "plane-body persistent-flight", plane_orbit),
        ("plane", "plane-3", "plane-body transient-flight", plane_orbit),
        ("satellite", "sat-1", "satellite-body", satellite_orbit),
        ("satellite", "sat-2", "satellite-body", satellite_orbit),
        ("satellite", "sat-3", "satellite-body", satellite_orbit),
    ):
        duration, begin = timings[pair]
        motion = (
            f'<animateMotion dur="{duration}s" begin="{begin}s" '
            f'rotate="auto" repeatCount="indefinite"><mpath href="#{orbit_id}"/>'
            '</animateMotion>'
        )
        gate = (
            f'<animate attributeName="opacity" values="{visibility_values}" '
            'keyTimes="0;.46;.54;.96;1" '
            f'dur="{duration}s" begin="{begin}s" repeatCount="indefinite"/>'
        )
        if kind == "plane":
            if pair == "plane-3":
                wake = '<path class="wake short" d="M-23 0 C-39 3 -59 10 -75 15"/>'
            else:
                wake = '<path class="wake long" d="M-23 0 C-52 5 -85 19 -116 29"/>'
            shape = (
                wake
                + '<path class="aircraft-silhouette" d="M23 0 Q23 3 17 4 '
                'L6 6 5 19 9 24 8 26 0 23 -8 26 -9 24 -5 19 -6 6 '
                '-17 9 -23 7 -23 4 -7 1 -5 -15 Q-4 -22 -2 -26 '
                'L0 -27 2 -26 Q4 -22 5 -15 L7 1 23 -4Z"/>'
            )
        else:
            shape = (
                '<rect class="satellite-core" x="-6" y="-6" width="12" height="12" rx="2"/>'
                '<path class="satellite-panel" d="M-23-5h12v10h-12zm34 0h12v10H11z"/>'
                '<path class="satellite-antenna" d="M0-6v-7l5-4"/>'
            )
        actor_markup.append(
            f'<g class="{css_class}">{motion}{gate}{shape}</g>'
        )

    trails = ""
    if side == "front":
        trails = (
            f'<use href="#{plane_orbit}" class="cirrus-haze cloud-a"/>'
            f'<use href="#{plane_orbit}" class="cirrus-core cloud-a"/>'
            f'<use href="#{plane_orbit}" class="cirrus-haze cloud-b"/>'
            f'<use href="#{plane_orbit}" class="cirrus-core cloud-b"/>'
        )
    return (
        f'<g class="mission-traffic {side}">'
        '<defs>'
        f'<path id="{plane_orbit}" d="M220 38 A190 142 0 1 1 220 322 A190 142 0 1 1 220 38" pathLength="1000"/>'
        f'<path id="{satellite_orbit}" d="M220 88 A202 92 0 1 1 220 272 A202 92 0 1 1 220 88" pathLength="1000"/>'
        '</defs>'
        f'<path class="orbit-line" d="M220 38 A190 142 0 1 1 220 322 A190 142 0 1 1 220 38"/>'
        f'<path class="orbit-line satellite-line" d="M220 88 A202 92 0 1 1 220 272 A202 92 0 1 1 220 88"/>'
        f'{trails}{"".join(actor_markup)}</g>'
    )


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
    if "change_from_baseline_j" not in display:
        baseline_rows = display.loc[display["scenario"] == "baseline", "total_ef_j"]
        if baseline_rows.empty:
            raise ValueError("Scenario summary is missing a baseline row.")
        display["change_from_baseline_j"] = (
            display["total_ef_j"] - float(baseline_rows.iloc[0])
        )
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
    display["change_from_baseline_pct"] = display["change_from_baseline_pct"].map(
        lambda value: f"{value:.1f}%" if np.isfinite(value) else "n/a"
    )
    return display.rename(
        columns={
            "altitude_offset_ft": "Altitude offset (ft)",
            "waypoint_count": "Waypoints",
            "total_ef_j": "Total energy forcing (J)",
            "change_from_baseline_j": "Change vs baseline (J)",
            "change_from_baseline_pct": "Change vs baseline (%)",
        }
    )[
        [
            "Scenario",
            "Altitude offset (ft)",
            "Waypoints",
            "Total energy forcing (J)",
            "Change vs baseline (J)",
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


def _render_route_explorer() -> None:
    if st.button("Clear route scenario results", key="clear_route_scenario"):
        st.session_state.pop("route_explorer_result", None)
        st.rerun()
    with st.expander("Step 2: Configure route & forecast", expanded=st.session_state.get("route_explorer_result") is None):
        st.subheader("Build a route scenario")
        st.caption("ROUTE AND FLIGHT CONDITIONS")
        st.write(
            "Choose an airport pair and departure time to build an illustrative "
            "A350 cruise scenario. We compare a generated great-circle baseline "
            "with fixed cruise altitude alternatives using forecast weather."
        )
        st.warning(
            "This does not retrieve a real flight or habitual airline route. The "
            "track is generated from airport coordinates; aircraft mass, speed, "
            "cruise level and engine efficiency are assumptions you can change. "
            "GFS is a forecast product, but this prototype is not operational flight planning."
        )
        st.caption(
            "Airport examples: LHR–JFK, LHR–SIN, LHR–DXB, LAX–HND, GRU–SYD and other combinations from the list. "
            "The forecast mode is limited to the next seven days; it does not provide seasonal weather outlooks."
        )
        left, right = st.columns(2)
        airport_options = list(AIRPORTS)
        with left:
            origin = st.selectbox(
                "Departure airport",
                airport_options,
                format_func=lambda code: f"{code} · {AIRPORTS[code][0]}",
            )
            cruise_altitude_ft = st.select_slider(
                "Baseline cruise altitude",
                options=[32000, 33000, 34000, 35000, 36000, 37000, 38000, 39000, 40000],
                value=36000,
                format_func=lambda value: f"FL{value // 100:03d}",
            )
            true_airspeed_m_s = st.slider(
                "Assumed cruise true airspeed (m/s)",
                min_value=180,
                max_value=270,
                value=230,
                step=5,
            )
        with right:
            destination_options = [code for code in airport_options if code != origin]
            destination = st.selectbox(
                "Destination airport",
                destination_options,
                index=destination_options.index("JFK") if "JFK" in destination_options else 0,
                format_func=lambda code: f"{code} · {AIRPORTS[code][0]}",
            )
        utc_now = datetime.now(timezone.utc)
        default_departure = (utc_now + timedelta(hours=8)).replace(
            minute=0, second=0, microsecond=0
        )
        departure_date = st.date_input(
            "Departure date (UTC)",
            value=default_departure.date(),
            min_value=utc_now.date(),
            max_value=utc_now.date() + timedelta(days=7),
        )
        departure_time = st.time_input(
            "Departure time (UTC)", value=default_departure.time()
        )
        with st.expander("Aircraft and fuel assumptions"):
            mass_kg = st.slider(
                "Initial aircraft mass (kg)", 180000, 300000, 245000, step=5000
            )
            efficiency = st.slider(
                "Overall engine efficiency assumption", 0.25, 0.45, 0.35, step=0.01,
                help="Illustrative assumption; it is not aircraft telemetry.",
            )
            fuel_price = st.number_input(
                "Optional fuel price (£/kg)", min_value=0.0, value=0.0, step=0.1,
                help="Set a price to view an indicative fuel-cost difference. Zero hides cost estimates.",
            )
        horizon_years = st.selectbox(
            "Climate comparison horizon", [100, 20],
            format_func=lambda value: f"GWP{value} · {value}-year horizon",
            key="route_climate_horizon",
        )

        if st.button("Build and analyse this route", type="primary", key="run_route_explorer"):
            st.session_state.pop("route_explorer_result", None)
            try:
                departure_utc = datetime.combine(
                    departure_date,
                    departure_time,
                    tzinfo=timezone.utc,
                )
                forecast_lead = departure_utc - datetime.now(timezone.utc)
                if forecast_lead < timedelta(hours=2):
                    raise ValueError(
                        "Choose a departure at least two hours from now so a "
                        "published forecast cycle is available."
                    )
                if forecast_lead > timedelta(days=7):
                    raise ValueError(
                        "This route explorer is limited to the next seven days; "
                        "it does not provide seasonal weather predictions."
                    )
                scenario_flights, route_metrics = build_route_scenarios(
                    origin,
                    destination,
                    departure_utc,
                    cruise_altitude_ft=cruise_altitude_ft,
                    true_airspeed_m_s=float(true_airspeed_m_s),
                    initial_mass_kg=float(mass_kg),
                    engine_efficiency=float(efficiency),
                )
                with st.spinner(
                    "Estimating OpenAP fuel and retrieving NOAA GFS forecast fields "
                    "for the five CoCiP scenarios. This may take several minutes..."
                ):
                    result = run_forecast_scenarios(
                        scenario_flights,
                        horizon_years=horizon_years,
                    )
                baseline_route = scenario_flights.loc[
                    scenario_flights["scenario"] == "baseline"
                ]
                result.update({
                    "route_csv": baseline_route.to_csv(index=False),
                    "route_scenarios_csv": scenario_flights.to_csv(index=False),
                    "route_metrics": route_metrics,
                    "aircraft_type": "A359",
                    "engine_type": "Trent XWB-84",
                    "duration_hours": route_metrics["estimated_cruise_time_hours"],
                    "waypoint_count": route_metrics["waypoint_count"],
                    "start_utc": departure_utc.isoformat(),
                    "end_utc": (
                        departure_utc
                        + timedelta(hours=route_metrics["estimated_cruise_time_hours"])
                    ).isoformat(),
                    "climate_horizon_years": horizon_years,
                    "performance_note": (
                        "OpenAP model estimate using the selected A359/Trent XWB-84 "
                        "profile; no aircraft-specific fuel curve is available."
                    ),
                    "weather_source": result["weather_source"],
                    "forecast_cycle_utc": result["forecast_cycle_utc"],
                    "coCiP_engine_mapping": result["coCiP_engine_mapping"],
                    "weather_csv": result["weather_csv"],
                    "fuel_price_gbp_per_kg": fuel_price,
                })
                st.session_state["route_explorer_result"] = result
                st.rerun()
            except RouteExplorerError as exc:
                st.error(f"Route analysis stopped: {exc}")
            except ValueError as exc:
                st.warning(f"Check the route settings: {exc}")
            except Exception as exc:
                st.error(
                    "An unexpected error stopped this route analysis. No result was "
                    "substituted. Expand the diagnostic details for the error."
                )
                with st.expander("Diagnostic details"):
                    st.code(f"{type(exc).__name__}: {exc}")

    result = st.session_state.get("route_explorer_result")
    if result is None:
        return
    st.subheader("Step 3: Compare route options")
    st.divider()
    metric_columns = st.columns(4)
    metric_columns[0].metric("Great-circle distance", f"{result['route_metrics']['great_circle_distance_km']:,.0f} km")
    metric_columns[1].metric("Estimated cruise time", f"{result['duration_hours']:.1f} h", help="Distance divided by selected true airspeed; wind and route procedures are not included.")
    metric_columns[2].metric("Weather", "GFS forecast", help=f"NOAA GFS at 1° grid resolution; forecast cycle {result['forecast_cycle_utc']}.")
    metric_columns[3].metric("Cases evaluated", "5", help="Baseline plus four fixed cruise altitude offsets.")

    st.caption(
        "The generated track is a great-circle geometry and the alternatives "
        "change cruise altitude only. They do not model airway routing, winds "
        "in elapsed time, climb/descent, payload, ATC restrictions or an actual "
        "filed route."
    )
    route = pd.read_csv(io.StringIO(result["route_csv"]))
    weather = pd.read_csv(io.StringIO(result["weather_csv"]))
    if st.button("Expand interactive globe", key="expand_route_globe"):
        _show_expanded_globe(route, weather, result["weather_source"])
    st.components.v1.html(
        _globe_html(route, weather, result["weather_source"]),
        height=600,
        scrolling=False,
    )
    route_scenarios = pd.read_csv(io.StringIO(result["route_scenarios_csv"]))
    st.subheader("2D flight and option comparison")
    st.caption(
        "All candidates follow the same generated horizontal route. The left "
        "panel shows that track in 2D; the right panel separates the five "
        "cruise-altitude cases."
    )
    route_fig, profile_fig = _route_profile_figures(route, route_scenarios)
    map_col, profile_col = st.columns(2)
    with map_col:
        st.pyplot(route_fig, use_container_width=True, clear_figure=True)
    with profile_col:
        st.pyplot(profile_fig, use_container_width=True, clear_figure=True)
    plt.close(route_fig)
    plt.close(profile_fig)
    if not weather.empty:
        choices = []
        weather_plot = pd.DataFrame({
            "time": pd.to_datetime(weather["time"], utc=True, errors="coerce")
        })
        if "air_temperature" in weather:
            weather_plot["Temperature (°C)"] = pd.to_numeric(weather["air_temperature"], errors="coerce") - 273.15
            choices.append("Temperature (°C)")
        if "rhi" in weather:
            weather_plot["Relative humidity over ice (%)"] = pd.to_numeric(weather["rhi"], errors="coerce") * 100
            choices.append("Relative humidity over ice (%)")
        if {"u_wind", "v_wind"}.issubset(weather.columns):
            weather_plot["Wind speed (m/s)"] = np.hypot(
                pd.to_numeric(weather["u_wind"], errors="coerce"),
                pd.to_numeric(weather["v_wind"], errors="coerce"),
            )
            choices.append("Wind speed (m/s)")
        if choices:
            selected_weather = st.selectbox("Forecast weather layer", choices, key="route_weather_layer")
            fig, ax = plt.subplots(figsize=(10, 3.4), facecolor="#f2f6f4")
            ax.set_facecolor("#f8fbf9")
            values = weather_plot[selected_weather].to_numpy(float)
            times = weather_plot["time"]
            ax.plot(times, values, color="#16836f", linewidth=2.4)
            if selected_weather == "Relative humidity over ice (%)":
                ax.axhline(100, color="#d6283c", linestyle="--", linewidth=1.4, label="Ice saturation (100%)")
                ax.fill_between(times, 100, values, where=values >= 100, color="#e09b33", alpha=.22, interpolate=True)
                ax.legend(frameon=False, loc="best")
            ax.set_title(f"{selected_weather} at CoCiP waypoints", loc="left", color="#082b54", fontweight="bold")
            ax.grid(color="#b7c9c2", alpha=.5, linewidth=.6)
            ax.set_ylabel(selected_weather)
            fig.autofmt_xdate()
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True, clear_figure=True)
            plt.close(fig)

    cocip_summary = pd.read_csv(io.StringIO(result["scenario_summary_csv"]))
    climate = pd.read_csv(io.StringIO(result["climate_summary_csv"]))
    climate = climate.merge(
        cocip_summary[["scenario", "altitude_offset_ft", "total_ef_j"]],
        on="scenario",
        how="left",
    )
    baseline_ef = float(
        climate.loc[climate["scenario"] == "baseline", "total_ef_j"].iloc[0]
    )
    if baseline_ef == 0:
        st.info(
            "The baseline CoCiP energy forcing is zero, so percentage changes "
            "are undefined. Absolute forcing, fuel and climate comparisons are "
            "still shown."
        )
    candidate = climate.loc[climate["net_co2e_change_kg_central"].idxmin()]
    if candidate["scenario"] == "baseline":
        st.success("The baseline is the lowest estimated climate-impact case among the tested altitude options.")
    elif candidate["net_co2e_change_kg_high"] < 0:
        st.success(f"{candidate['scenario']} has a negative net CO₂e estimate across the displayed ERF/RF sensitivity interval.")
    elif candidate["net_co2e_change_kg_low"] > 0:
        st.info("The baseline is preferable under the selected metric; tested altitude changes add more CO₂e than their estimated contrail benefit.")
    else:
        st.warning("The lowest central estimate is sensitive to the ERF/RF range; the comparison does not establish a robust preferred option.")
    st.caption(
        f"Net comparison uses GWP{result['climate_horizon_years']}, OpenAP fuel-derived direct CO₂, "
        "and the simplified CoCiP energy-forcing conversion. The sensitivity interval "
        "only varies ERF/RF; it is not total model uncertainty."
    )
    climate_columns = [
        "scenario", "altitude_offset_ft", "total_ef_j", "additional_fuel_kg",
        "additional_combustion_co2_kg", "avoided_contrail_co2e_kg_central",
        "net_co2e_change_kg_central", "net_co2e_change_kg_low", "net_co2e_change_kg_high",
    ]
    display = climate[climate_columns].rename(columns={
        "scenario": "Scenario", "altitude_offset_ft": "Altitude offset (ft)",
        "total_ef_j": "CoCiP energy forcing (J)", "additional_fuel_kg": "Fuel change (kg)",
        "additional_combustion_co2_kg": "Direct CO₂ change (kg)",
        "avoided_contrail_co2e_kg_central": "Avoided contrail CO₂e (kg)",
        "net_co2e_change_kg_central": "Net CO₂e change (kg)",
        "net_co2e_change_kg_low": "Net range low (kg)",
        "net_co2e_change_kg_high": "Net range high (kg)",
    })
    if result["fuel_price_gbp_per_kg"] > 0:
        display["Fuel-cost change (£)"] = (
            climate["additional_fuel_kg"] * result["fuel_price_gbp_per_kg"]
        )
    st.subheader("Colour-coded scenario calculations")
    st.caption("Colours identify the same altitude option across the route profile and all comparison charts. Net CO₂e bars include the ERF/RF sensitivity interval.")
    energy_fig = _scenario_bar_figure(
        climate,
        value_column="total_ef_j",
        title="CoCiP contrail energy forcing",
        xlabel="Integrated energy forcing (J)",
    )
    st.pyplot(energy_fig, use_container_width=True, clear_figure=True)
    plt.close(energy_fig)
    fuel_fig = _scenario_bar_figure(
        climate,
        value_column="additional_fuel_kg",
        title="Estimated fuel change from baseline",
        xlabel="OpenAP fuel change (kg)",
    )
    st.pyplot(fuel_fig, use_container_width=True, clear_figure=True)
    plt.close(fuel_fig)
    climate_fig = _scenario_bar_figure(
        climate,
        value_column="net_co2e_change_kg_central",
        title=f"Net change under GWP{result['climate_horizon_years']}",
        xlabel="Net CO₂e change (kg; lower is preferable)",
        low_column="net_co2e_change_kg_low",
        high_column="net_co2e_change_kg_high",
    )
    st.pyplot(climate_fig, use_container_width=True, clear_figure=True)
    plt.close(climate_fig)
    st.dataframe(display, hide_index=True, use_container_width=True)
    if result["fuel_price_gbp_per_kg"] > 0:
        st.caption(
            f"Fuel-cost changes use your entered £{result['fuel_price_gbp_per_kg']:.2f}/kg assumption. "
            "They exclude time, handling, and other operating costs."
        )
    with st.expander("What this estimate assumes"):
        st.markdown(
            """
            - The baseline is a generated great-circle track between airport reference points; it is not a habitual airline route.
            - Aircraft type/engine are A350-900 / Trent XWB-84. Mass, true airspeed and engine efficiency are user-set assumptions.
            - Forecast weather is NOAA GFS at 1° grid spacing. Forecast availability, representativeness and CoCiP uncertainty are not fully quantified.
            - OpenAP uses a generic A359 fuel curve. The altitude alternatives retain baseline timing and horizontal position; climb/descent fuel and wind-driven time changes are absent.
            - Climate comparison is a simplified GWP-style estimate. A negative result is not an operational recommendation or proof of a real-world climate benefit.
            - GFS forecast cycle selection uses a six-hour publication buffer. The installed CoCiP emissions mapping is checked against the selected OpenAP Trent XWB-84 engine before the run; incompatible mappings stop the calculation.
            """
        )
        st.markdown(
            f"CoCiP emissions engine mapping: {result['coCiP_engine_mapping']}. "
            "Airport reference data: [OurAirports open data](https://ourairports.com/data/). "
            "Forecast access: [pycontrails GFSForecast documentation](https://py.contrails.org/api/pycontrails.datalib.gfs.GFSForecast.html)."
        )
    for warning in result.get("model_warnings", []):
        st.caption(f"Model note: {warning}")
    st.download_button(
        "Download route scenario calculations",
        data=result["scenario_csv"],
        file_name="route_explorer_cocip_scenarios.csv",
        mime="text/csv",
    )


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
    orbit_timings = _mission_orbit_timings()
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
        html, body, [data-testid="stAppViewContainer"] {
            font-family: "Source Sans", "Segoe UI", sans-serif;
        }
        h1, h2, h3, [data-testid="stHeading"] {
            font-family: "Source Serif", Georgia, serif;
        }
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
            align-items: center;
            justify-content: space-between;
            gap: 2rem;
            min-height: 360px;
            margin: 0 0 1.8rem 0;
            padding: 2.8rem 3rem;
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
        .mission-copy { width: 58%; }
        .mission-visual {
            position: absolute;
            z-index: 1;
            width: min(43%, 490px);
            right: 2%;
            top: 0;
            height: 100%;
            display: grid;
            place-items: center;
            opacity: .95;
        }
        .mission-visual svg { width: 100%; max-height: 350px; overflow: visible; }
        .orbit-ring { fill: none; stroke: rgba(166,240,207,.16); stroke-width: 1; }
        .globe-grid { fill: none; stroke: rgba(166,240,207,.23); stroke-width: 1; }
        .flight-line { fill: none; stroke: #fb786f; stroke-width: 2; stroke-dasharray: 4 8; }
        .contrail-haze { fill: none; stroke: #e8f5ff; stroke-width: 16; stroke-linecap: round; opacity: .18; filter: url(#contrailBlur); animation: contrail-breathe 5s ease-in-out infinite alternate; }
        .contrail-body { fill: none; stroke: url(#contrailFade); stroke-width: 5; stroke-linecap: round; opacity: .78; }
        .contrail-core { fill: none; stroke: #f1f8ff; stroke-width: 1.5; stroke-linecap: round; opacity: .72; }
        .mission-traffic { pointer-events:none; }
        .mission-traffic .orbit-line { fill:none;stroke:rgba(255,210,216,.26);stroke-width:1;stroke-dasharray:2 6; }
        .mission-traffic .satellite-line { stroke:rgba(255,217,148,.24); }
        .mission-traffic .aircraft-silhouette { fill:#fff0ee;filter:drop-shadow(0 0 4px rgba(255,190,202,.9)); }
        .mission-traffic .satellite-core { fill:#ffd994;filter:drop-shadow(0 0 5px rgba(255,211,148,.8)); }
        .mission-traffic .satellite-panel { fill:#f26f78;stroke:#ffe1d1;stroke-width:1; }
        .mission-traffic .satellite-antenna { fill:none;stroke:#ffd994;stroke-width:1.5; }
        .mission-traffic .wake { fill:none;stroke-linecap:round; }
        .mission-traffic .wake.long { stroke:#fff1ed;stroke-width:5;opacity:.46;filter:url(#contrailBlur); }
        .mission-traffic .wake.short { stroke:#fff1ed;stroke-width:3;opacity:.55;animation:wake-dissipate 2.8s ease-out infinite; }
        .mission-traffic .cirrus-haze { fill:none;stroke:#f4eeeb;stroke-width:9;opacity:.16;stroke-linecap:round;filter:url(#contrailBlur); }
        .mission-traffic .cirrus-core { fill:none;stroke:#fff8f4;stroke-width:2;opacity:.27;stroke-linecap:round; }
        .mission-traffic .cloud-a { stroke-dasharray:190 810;stroke-dashoffset:0; }
        .mission-traffic .cloud-b { stroke-dasharray:155 845;stroke-dashoffset:-455; }
        @keyframes wake-dissipate { 0% { opacity:.62; } 100% { opacity:.04; } }
        @keyframes contrail-breathe { from { opacity: .11; } to { opacity: .26; } }
        @media (prefers-reduced-motion: reduce) { .mission-traffic { display:none; } .contrail-haze,.wake.short { animation:none; } .wake.short { opacity:.25; } }
        .flight-point { fill: #a6f0cf; stroke: #082b54; stroke-width: 4; }
        .workflow-intro { margin: 1.5rem 0 .35rem; color: #61738a; font-size: .92rem; }
        .journey-wrap { display:flex;align-items:center;gap:1.3rem;margin:.3rem 0 1.4rem;padding:1rem 1.2rem;border:1px solid #d4e0dc;border-radius:15px;background:rgba(255,255,255,.76);box-shadow:0 6px 20px rgba(19,47,67,.045); }
        .journey-mode { flex:0 0 auto;padding:.5rem .7rem;border-radius:8px;color:#0b6e60;background:#e3f2ec;font:600 .66rem 'IBM Plex Mono',monospace;letter-spacing:.04em;text-transform:uppercase; }
        .journey-chain { display:flex;align-items:center;justify-content:space-between;gap:.6rem;flex:1; }
        .journey-step { display:flex;align-items:center;gap:.5rem;color:#91a0ad;font-size:.74rem;font-weight:600;white-space:nowrap; }
        .journey-step span { display:grid;place-items:center;width:25px;height:25px;border:1px solid #c8d4d0;border-radius:50%;color:#82939e;font:600 .62rem 'IBM Plex Mono',monospace; }
        .journey-step.complete { color:#16836f; }
        .journey-step.complete span { color:white;border-color:#16836f;background:#16836f; }
        .journey-step.current { color:#082b54; }
        .journey-step.current span { color:white;border-color:#d6283c;background:#d6283c;box-shadow:0 0 0 4px rgba(214,40,60,.11); }
        .journey-chain i { height:1px;min-width:18px;flex:1;background:#d4e0dc; }
        .workflow-card {
            min-height: 142px;
            padding: 1.25rem 1.35rem;
            border: 1px solid #d4e0dc;
            border-radius: 16px;
            background: rgba(255,255,255,.88);
            box-shadow: 0 9px 28px rgba(19,47,67,.055);
        }
        .workflow-card.dark { color: #f7fbff; border-color: #123b5c; background: linear-gradient(140deg,#082b54,#164675); }
        .workflow-kicker { color: #16836f; font: 600 .64rem 'IBM Plex Mono',monospace; letter-spacing: .12em; text-transform: uppercase; }
        .workflow-card.dark .workflow-kicker { color: #a6f0cf; }
        .workflow-title { margin: .65rem 0 .35rem; color: #082b54; font: 650 1.08rem 'Source Serif',Georgia,serif; }
        .workflow-card.dark .workflow-title { color: white; }
        .workflow-copy { margin: 0; color: #61738a; font-size: .78rem; line-height: 1.55; }
        .workflow-card.dark .workflow-copy { color: #c5d8e2; }
        [data-testid="stRadio"] [role="radiogroup"] { gap: .75rem; }
        [data-testid="stRadio"] [role="radio"] { padding: .45rem .2rem; }
        [data-testid="stRadio"] [role="radio"] > div:first-child { border-color: #91aaa3; }
        [data-testid="stRadio"] [role="radio"][aria-checked="true"] > div:first-child { border-color: var(--green); background-color: var(--green); }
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
            .mission-hero { min-height: 315px; padding: 1.6rem; }
            .mission-copy { width: 70%; }
            .mission-visual { width: 48%; right: -7%; opacity: .56; }
            .mission-mark { display: none; }
            .block-container { padding-top: 1.2rem; }
        }
        @media (max-width: 520px) {
            .mission-hero { min-height: 340px; align-items: flex-start; padding: 1.5rem; }
            .mission-copy { width: 100%; }
            .mission-visual { width: 64%; right: -14%; top: 25%; height: 75%; opacity: .32; }
            .mission-subtitle { max-width: 90%; font-size: .9rem; }
            .journey-wrap { align-items:flex-start;flex-direction:column;gap:.8rem; }
            .journey-chain { width:100%;gap:.3rem; }
            .journey-step { flex-direction:column;gap:.3rem;font-size:.58rem; }
            .journey-chain i { min-width:8px;margin-bottom:1.1rem; }
        }
        </style>
        <section class="mission-hero">
          <div class="mission-copy">
            <div class="mission-kicker">Aerospace research · Brunel University London</div>
            <h1 class="mission-title">When the sky<br>leaves a <span style="color:#a6f0cf">trace.</span></h1>
            <p class="mission-subtitle">Explore how flight paths interact with the upper atmosphere. Compare contrail scenarios alongside fuel and climate trade-offs.</p>
          </div>
          <div class="mission-visual" aria-hidden="true">
            <svg viewBox="0 0 440 360" role="presentation">
              <defs>
                <radialGradient id="globeFill" cx="32%" cy="28%"><stop offset="0" stop-color="#2a7180"/><stop offset=".48" stop-color="#164664"/><stop offset="1" stop-color="#06182a"/></radialGradient>
                <linearGradient id="contrailFade" x1="146" y1="161" x2="283" y2="135" gradientUnits="userSpaceOnUse"><stop stop-color="#d9edff" stop-opacity=".12"/><stop offset=".52" stop-color="#f5faff" stop-opacity=".8"/><stop offset="1" stop-color="#d9edff" stop-opacity=".38"/></linearGradient>
                <filter id="contrailBlur" x="-30%" y="-100%" width="160%" height="300%"><feGaussianBlur stdDeviation="5"/></filter>
                <clipPath id="globeClip"><circle cx="220" cy="180" r="126"/></clipPath>
              </defs>
              <ellipse class="orbit-ring" cx="220" cy="180" rx="195" ry="71" transform="rotate(-23 220 180)"/>
              <ellipse class="orbit-ring" cx="220" cy="180" rx="182" ry="99" transform="rotate(22 220 180)"/>
              <!--MISSION_ORBIT_BACK-->
              <circle cx="220" cy="180" r="132" fill="url(#globeFill)" stroke="rgba(166,240,207,.35)"/>
              <g clip-path="url(#globeClip)">
                <ellipse class="globe-grid" cx="220" cy="180" rx="125" ry="42"/>
                <ellipse class="globe-grid" cx="220" cy="180" rx="125" ry="84"/>
                <ellipse class="globe-grid" cx="220" cy="180" rx="48" ry="126"/>
                <ellipse class="globe-grid" cx="220" cy="180" rx="91" ry="126"/>
                <path d="M100 137 132 116l21-29 23 9 20-17 20 17 19-5 20 21 26 9 13 23-18 14-26-2-14 22-24 3-13 25-27-7-14-19-23 2-12-20-26-5-5-19z" fill="#87c9a8" opacity=".37"/>
                <path d="M227 207 255 211l17 23-8 20 12 20-11 26-18 16-7-27-13-17 4-23-10-17z" fill="#87c9a8" opacity=".31"/>
              </g>
              <!--MISSION_ORBIT_FRONT-->
              <path class="contrail-haze" d="M146 161Q208 92 283 135"/>
              <path class="contrail-body" d="M146 161Q208 92 283 135"/>
              <path class="contrail-core" d="M146 161Q208 92 283 135"/>
              <path class="flight-line" d="M146 161Q208 92 283 135"/>
              <circle class="flight-point" cx="146" cy="161" r="5"/><circle class="flight-point" cx="283" cy="135" r="5"/>
              <text x="27" y="323" fill="#8ca6b3" font-size="9" font-family="monospace" letter-spacing="1.4">ATMOSPHERE · TRAJECTORY · CLIMATE</text>
            </svg>
          </div>
          <div class="mission-mark">Research prototype<br><strong>01 / A350</strong></div>
        </section>
        """
        .replace("<!--MISSION_ORBIT_BACK-->", _mission_orbit_layer("back", orbit_timings))
        .replace("<!--MISSION_ORBIT_FRONT-->", _mission_orbit_layer("front", orbit_timings)),
        unsafe_allow_html=True,
    )
    st.caption(
        "Research use only · Outputs are exploratory and not validated for "
        "operational flight planning."
    )
    workflow = st.session_state.get("analysis_workflow")
    if workflow is None:
        st.markdown(
            '<div class="workflow-intro">Choose how you want to begin. '
            'You can explore with an example route or bring an authorized flight file.</div>',
            unsafe_allow_html=True,
        )
        workflow_left, workflow_right = st.columns(2, gap="large")
        with workflow_left:
            st.markdown(
                '<div class="workflow-card"><div class="workflow-kicker">Start without a file</div>'
                '<div class="workflow-title">Explore a route</div>'
                '<p class="workflow-copy">Choose a supported airport pair, departure time, and weather forecast. The route is generated for this research scenario.</p></div>',
                unsafe_allow_html=True,
            )
            if st.button("Start route exploration", type="primary", use_container_width=True, key="choose_route_workflow"):
                st.session_state["analysis_workflow"] = "route"
                st.rerun()
        with workflow_right:
            st.markdown(
                '<div class="workflow-card dark"><div class="workflow-kicker">Start with your data</div>'
                '<div class="workflow-title">Analyse a flight</div>'
                '<p class="workflow-copy">Upload an authorized flight trajectory, then pair it with historical ERA5 weather for the analysis.</p></div>',
                unsafe_allow_html=True,
            )
            if st.button("Start with a flight file", use_container_width=True, key="choose_upload_workflow"):
                st.session_state["analysis_workflow"] = "upload"
                st.rerun()
        return

    result_key = "route_explorer_result" if workflow == "route" else "run_result"
    has_results = st.session_state.get(result_key) is not None
    _render_journey_progress(3 if has_results else 2, workflow)
    nav_col, _ = st.columns([1, 5])
    with nav_col:
        if st.button("Back to start", key="change_analysis_workflow"):
            st.session_state.pop("analysis_workflow", None)
            st.rerun()

    if workflow == "route":
        _render_route_explorer()
        return
    with st.expander("Step 2: Configure uploaded-flight analysis", expanded=st.session_state.get("run_result") is None):
        _render_project_information()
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
                st.rerun()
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

    st.subheader("Step 3: Compare flight scenarios")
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
    if st.button("Expand interactive globe", key="expand_upload_globe"):
        _show_expanded_globe(route, weather, result["weather_source"])
    st.components.v1.html(
        _globe_html(route, weather, result["weather_source"]),
        height=620,
        scrolling=False,
    )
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

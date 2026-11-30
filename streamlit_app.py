from __future__ import annotations

import hmac
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from analyze_cocip_scenarios import summarize_scenarios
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

        scenario_summary = summarize_scenarios(pd.read_csv(result_path))
        summary = summary_path.read_text(encoding="utf-8")
        summary = summary.replace(str(work_dir), "[temporary run directory]")
        summary = summary.replace(cds_key, "[redacted]")
        return {
            "scenario_csv": result_path.read_bytes(),
            "scenario_summary_csv": scenario_summary.to_csv(index=False),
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
        page_title="Contrail Research Prototype",
        page_icon="✈",
        layout="wide",
    )
    st.title("Persistent Contrail Avoidance Research")
    st.caption(
        "Academic research prototype only. Results are exploratory and are "
        "not validated for operational flight planning."
    )
    st.write(
        "Upload a flight CSV in the documented format to create baseline and "
        "fixed-altitude-offset CoCiP results. Fuel estimation is not included "
        "in this web app because it requires a verified engine variant."
    )
    st.warning(
        "Only upload flight data you are authorized to share. The file is sent "
        "to the Streamlit host for processing. This app uses temporary files "
        "and does not save uploads to a permanent database, but the hosting "
        "provider operates the server."
    )
    st.info(
        f"Run limits: {MAX_UPLOAD_BYTES // (1024 * 1024)} MB per CSV, "
        f"{MAX_WAYPOINTS} waypoints, at most "
        f"{MAX_FLIGHT_DURATION_HOURS} hours per flight, a buffered weather "
        f"area up to {MAX_WEATHER_AREA_LONGITUDE_DEGREES:g} degrees wide by "
        f"{MAX_WEATHER_AREA_LATITUDE_DEGREES:g} degrees tall, one CoCiP "
        "analysis attempt per browser session, and a 10-minute run timeout."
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

    uploaded_file = st.file_uploader(
        "Choose one flight CSV",
        type=["csv"],
        key="flight_upload",
        help="Use the documented raw flight CSV format. Maximum size: 5 MB.",
    )
    consent = st.checkbox(
        "I am authorized to upload this flight data and understand it will be "
        "processed by the hosted app.",
        key="upload_consent",
    )

    attempted = st.session_state.get("run_attempted", False)
    run_clicked = st.button(
        "Run CoCiP baseline and altitude scenarios",
        type="primary",
        disabled=uploaded_file is None or not consent or attempted,
    )
    if run_clicked and uploaded_file is not None and consent:
        st.session_state["run_attempted"] = True
        try:
            content = uploaded_file.getvalue()
            duration_hours = validate_uploaded_flight(content)
            with st.spinner(
                "Validating the flight, retrieving ERA5, and running CoCiP..."
            ):
                result = _run_analysis(
                    content,
                    cds_url=cds_url,
                    cds_key=cds_key,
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
    left, right = st.columns(2)
    with left:
        st.image(result["route_plot"], caption="Uploaded flight route")
    with right:
        st.image(result["altitude_plot"], caption="Uploaded flight altitude")

    st.subheader("Altitude scenario comparison")
    st.write(
        "Compare total CoCiP energy forcing for the baseline with four "
        "fixed-altitude-offset scenarios. The percentage is relative to the "
        "baseline result."
    )
    st.caption(
        "This is a comparison of model outputs only. It is not a fuel-penalty "
        "estimate, a net climate-benefit assessment, or an operational "
        "recommendation."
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


if __name__ == "__main__":
    main()

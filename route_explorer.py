"""No-upload route scenarios using explicit geometry and performance assumptions."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import warnings

import numpy as np
import pandas as pd
from pycontrails import Flight
from pycontrails.datalib.gfs import GFSForecast
from pycontrails.models.cocip import Cocip
from pycontrails.models.emissions import Emissions

from aircraft_performance import estimate_scenario_fuel
from analyze_cocip_scenarios import summarize_scenarios
from climate_assessment import assess_climate_scenarios
from run_cocip import _evaluate_cocip
from trajectory_scenarios import create_altitude_scenarios

EARTH_RADIUS_KM = 6371.0088
CRUISE_WINGSPAN_M = 64.75
CRUISE_OFFSETS_FT = (1000, -1000, 2000, -2000)
GFS_GRID_DEGREES = 1.0
GFS_PRESSURE_LEVELS_HPA = (300, 250, 200, 150)
GFS_OPTIONAL_MODULES = {
    "cfgrib": "cfgrib",
    "eccodes": "eccodes",
    "netCDF4": "netCDF4",
    "platformdirs": "platformdirs",
    "s3fs": "s3fs",
    "tqdm": "tqdm",
}
MAX_CONTRAIL_AGE_HOURS = 10

# A small set of recognizable, geographically distributed route examples.
# Coordinates are airport reference coordinates; generated tracks are scenarios,
# not airline flight plans or observed routes.
AIRPORTS: dict[str, tuple[str, float, float]] = {
    "LHR": ("London Heathrow", 51.4700, -0.4543),
    "JFK": ("New York JFK", 40.6413, -73.7781),
    "SIN": ("Singapore Changi", 1.3644, 103.9915),
    "DXB": ("Dubai International", 25.2532, 55.3657),
    "LAX": ("Los Angeles International", 33.9416, -118.4085),
    "HND": ("Tokyo Haneda", 35.5494, 139.7798),
    "GRU": ("São Paulo Guarulhos", -23.4356, -46.4731),
    "SYD": ("Sydney Kingsford Smith", -33.9399, 151.1753),
}


class RouteExplorerError(RuntimeError):
    """Actionable failure from route performance, forecast, or CoCiP stages."""


def _check_gfs_dependencies() -> None:
    """Fail once with the complete set of missing pycontrails GFS extras."""
    missing = [
        package
        for module, package in GFS_OPTIONAL_MODULES.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise RouteExplorerError(
            "The no-upload forecast needs pycontrails GFS dependencies that are "
            f"missing: {', '.join(missing)}. Install the project's current "
            "requirements.txt (which includes pycontrails[gfs]) and restart "
            "the app."
        )


def _great_circle_distance_km(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    phi1, phi2 = np.radians([lat1, lat2])
    delta_phi = phi2 - phi1
    delta_lon = np.radians(lon2 - lon1)
    haversine = (
        np.sin(delta_phi / 2) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lon / 2) ** 2
    )
    central_angle = 2 * np.arctan2(np.sqrt(haversine), np.sqrt(1 - haversine))
    return float(EARTH_RADIUS_KM * central_angle)


def build_route_scenarios(
    origin: str,
    destination: str,
    departure_utc: datetime,
    *,
    cruise_altitude_ft: int = 36000,
    true_airspeed_m_s: float = 230.0,
    initial_mass_kg: float = 245000.0,
    engine_efficiency: float = 0.35,
    waypoint_count: int = 80,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Create a spherical great-circle baseline and constant-altitude variants.

    Time is estimated from great-circle distance / selected true airspeed, with
    no wind or route-procedure correction. All quantities remain scenario inputs.
    """
    origin, destination = origin.upper(), destination.upper()
    if origin not in AIRPORTS or destination not in AIRPORTS:
        raise ValueError("Choose airports from the available route examples.")
    if origin == destination:
        raise ValueError("Departure and destination airports must differ.")
    if departure_utc.tzinfo is None:
        raise ValueError("Departure time must include a UTC timezone.")
    if not 2 <= waypoint_count <= 200:
        raise ValueError("Waypoint count must be between 2 and 200.")
    if not 30000 <= cruise_altitude_ft <= 40000:
        raise ValueError("Cruise altitude must be between 30,000 and 40,000 ft.")
    if not 180 <= true_airspeed_m_s <= 270:
        raise ValueError("True airspeed must be between 180 and 270 m/s.")
    if not 180000 <= initial_mass_kg <= 300000:
        raise ValueError("Initial mass must be between 180,000 and 300,000 kg.")
    if not 0.25 <= engine_efficiency <= 0.45:
        raise ValueError("Engine efficiency assumption must be between 0.25 and 0.45.")

    _, lat1, lon1 = AIRPORTS[origin]
    _, lat2, lon2 = AIRPORTS[destination]
    start_vector = np.array([
        np.cos(np.radians(lat1)) * np.cos(np.radians(lon1)),
        np.cos(np.radians(lat1)) * np.sin(np.radians(lon1)),
        np.sin(np.radians(lat1)),
    ])
    end_vector = np.array([
        np.cos(np.radians(lat2)) * np.cos(np.radians(lon2)),
        np.cos(np.radians(lat2)) * np.sin(np.radians(lon2)),
        np.sin(np.radians(lat2)),
    ])
    angle = float(np.arccos(np.clip(np.dot(start_vector, end_vector), -1.0, 1.0)))
    fraction = np.linspace(0.0, 1.0, waypoint_count)
    if angle < 1e-10:
        vectors = np.repeat(start_vector[None, :], waypoint_count, axis=0)
    else:
        vectors = (
            np.sin((1 - fraction) * angle)[:, None] * start_vector[None, :]
            + np.sin(fraction * angle)[:, None] * end_vector[None, :]
        ) / np.sin(angle)
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    latitudes = np.degrees(np.arcsin(vectors[:, 2]))
    longitudes = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))

    distance_km = EARTH_RADIUS_KM * angle
    duration_seconds = distance_km * 1000.0 / true_airspeed_m_s
    departure = pd.Timestamp(departure_utc).tz_convert("UTC")
    times = departure + pd.to_timedelta(fraction * duration_seconds, unit="s")
    baseline = pd.DataFrame({
        "time": times,
        "longitude": longitudes,
        "latitude": latitudes,
        "altitude": np.full(waypoint_count, cruise_altitude_ft * 0.3048),
        "true_airspeed": np.full(waypoint_count, true_airspeed_m_s),
        "mach_number": np.full(waypoint_count, true_airspeed_m_s / 295.0),
        "aircraft_mass": np.full(waypoint_count, initial_mass_kg),
        "engine_efficiency": np.full(waypoint_count, engine_efficiency),
        "aircraft_type": "A359",
        "engine_type": "Trent XWB-84",
        "wingspan": CRUISE_WINGSPAN_M,
        "flight_id": f"explore_{origin}_{destination}",
    })
    scenarios = create_altitude_scenarios(baseline, CRUISE_OFFSETS_FT)
    scenarios["engine_type"] = "Trent XWB-84"
    return scenarios, {
        "great_circle_distance_km": float(distance_km),
        "estimated_cruise_time_hours": float(duration_seconds / 3600.0),
        "waypoint_count": int(waypoint_count),
    }


def run_forecast_scenarios(
    scenarios: pd.DataFrame,
    *,
    horizon_years: int = 100,
) -> dict[str, object]:
    """Estimate fuel and run five CoCiP cases using current GFS forecast fields."""
    _check_gfs_dependencies()
    try:
        fuel_waypoints, fuel_summary = estimate_scenario_fuel(scenarios)
    except (ValueError, KeyError, RuntimeError) as exc:
        raise RouteExplorerError(f"OpenAP fuel estimation failed: {exc}") from exc
    fuel_waypoints["fuel_flow"] = fuel_waypoints["openap_fuel_flow_kg_s"]
    fuel_waypoints["aircraft_mass"] = fuel_waypoints["openap_aircraft_mass_kg"]

    try:
        emissions_model = Emissions()
    except Exception as exc:
        raise RouteExplorerError(f"CoCiP emissions database could not be loaded: {exc}") from exc
    if "A359" not in emissions_model.default_engines.index:
        raise ValueError("The installed CoCiP emissions database has no A359 engine mapping.")
    engine = emissions_model.default_engines.loc["A359"]
    if "TRENT XWB-84" not in str(engine["engine_name"]).upper():
        raise ValueError(
            "The installed CoCiP A359 engine mapping does not match the selected "
            "OpenAP Trent XWB-84 engine."
        )
    flights = []
    for scenario, frame in fuel_waypoints.groupby("scenario", sort=False):
        frame = frame.sort_values("time").reset_index(drop=True)
        flights.append(Flight(frame, attrs={
            "aircraft_type": "A359",
            "engine_type": "Trent XWB-84",
            "engine_uid": str(engine["engine_uid"]),
            "n_engine": int(engine["n_engine"]),
        }))

    flight_start = pd.to_datetime(scenarios["time"], utc=True).min()
    flight_end = pd.to_datetime(scenarios["time"], utc=True).max()
    forecast_end = flight_end + pd.Timedelta(hours=MAX_CONTRAIL_AGE_HOURS + 1)
    time_bounds = (flight_start.floor("h"), forecast_end.ceil("h"))
    # GFS cycles are published with a delay. Use a conservative 6-hour lag so
    # a near-future departure does not request a cycle that has not arrived yet.
    forecast_time = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=6)).floor("6h")
    gfs_met = None
    gfs_rad = None
    try:
        gfs_met = GFSForecast(
            time_bounds,
            variables=Cocip.met_variables,
            pressure_levels=list(GFS_PRESSURE_LEVELS_HPA),
            grid=GFS_GRID_DEGREES,
            forecast_time=forecast_time,
            show_progress=False,
            cache_download=True,
        ).open_metdataset()
        gfs_rad = GFSForecast(
            time_bounds,
            variables=Cocip.rad_variables,
            grid=GFS_GRID_DEGREES,
            forecast_time=forecast_time,
            show_progress=False,
            cache_download=True,
        ).open_metdataset()
    except ModuleNotFoundError as exc:
        if gfs_met is not None:
            gfs_met.data.close()
        if gfs_rad is not None:
            gfs_rad.data.close()
        if exc.name == "platformdirs":
            raise RouteExplorerError(
                "Forecast caching needs platformdirs. Reinstall the current "
                "requirements.txt on the app host, then restart the app."
            ) from exc
        raise RouteExplorerError(f"GFS forecast dependency is missing: {exc}") from exc
    except Exception as exc:
        if gfs_met is not None:
            gfs_met.data.close()
        if gfs_rad is not None:
            gfs_rad.data.close()
        raise RouteExplorerError(
            "GFS forecast data could not be retrieved for these dates. Check "
            "forecast coverage and network access. Details: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    try:
        with warnings.catch_warnings(record=True) as model_warnings:
            warnings.simplefilter("always")
            evaluated = _evaluate_cocip(
                gfs_met,
                gfs_rad,
                flights,
                rhi_adj=0.98,
                max_age_hours=MAX_CONTRAIL_AGE_HOURS,
            )
        result_frames = [flight.to_dataframe() for flight in evaluated]
        cocip_results = pd.concat(result_frames, ignore_index=True)
    except Exception as exc:
        raise RouteExplorerError(
            "CoCiP could not evaluate the GFS weather for this route. "
            f"Details: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        if gfs_met is not None:
            gfs_met.data.close()
        if gfs_rad is not None:
            gfs_rad.data.close()

    try:
        cocip_summary = summarize_scenarios(cocip_results)
        climate_summary = assess_climate_scenarios(
            cocip_summary,
            fuel_summary,
            horizon_years=horizon_years,
        )
    except (ValueError, KeyError) as exc:
        raise RouteExplorerError(
            f"Scenario or climate comparison could not be assembled: {exc}"
        ) from exc
    baseline = cocip_results.loc[cocip_results["scenario"] == "baseline"].copy()
    warnings_text = [str(item.message) for item in model_warnings]
    return {
        "scenario_csv": cocip_results.to_csv(index=False),
        "scenario_summary_csv": cocip_summary.to_csv(index=False),
        "performance_summary_csv": fuel_summary.to_csv(index=False),
        "climate_summary_csv": climate_summary.to_csv(index=False),
        "weather_csv": baseline.to_csv(index=False),
        "model_warnings": warnings_text,
        "weather_source": "NOAA GFS forecast · 1° grid",
        "forecast_cycle_utc": forecast_time.isoformat(),
        "coCiP_engine_mapping": str(engine["engine_name"]),
    }

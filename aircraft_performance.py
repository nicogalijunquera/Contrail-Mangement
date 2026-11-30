"""Dynamic en-route fuel estimates using OpenAP aircraft performance models."""

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import openap
import pandas as pd
from openap import FuelFlow, prop

from cli_utils import prepare_output_paths, validate_run_name
from fuel_analysis import (
    UK_2026_AVIATION_TURBINE_FUEL_CO2_KG_PER_KG,
    integrate_fuel_burn_kg,
)

BASE = Path(__file__).resolve().parent
INPUT = BASE / "outputs" / "a350_cocip_altitude_scenarios.csv"
OUTPUT_WAYPOINTS = BASE / "outputs" / "a350_openap_fuel_waypoints.csv"
OUTPUT_SUMMARY = BASE / "outputs" / "a350_openap_fuel_summary.csv"

METRES_TO_FEET = 1.0 / 0.3048
METRES_PER_SECOND_TO_KNOTS = 1.9438444924406
ISA_SEA_LEVEL_TEMPERATURE_K = 288.15
ISA_TROPOPAUSE_ALTITUDE_M = 11000.0
ISA_LAPSE_RATE_K_PER_M = 0.0065
ISA_TROPOPAUSE_TEMPERATURE_K = 216.65


def available_aircraft_types() -> tuple[str, ...]:
    """Return aircraft types with native OpenAP performance profiles."""
    return tuple(sorted(code.upper() for code in prop.available_aircraft()))


def _numeric_column(data: pd.DataFrame, column: str) -> np.ndarray:
    try:
        values = pd.to_numeric(data[column], errors="raise").to_numpy(
            dtype=np.float64
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{column!r} values must be numeric.") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{column!r} values must be finite.")
    return values


def _single_text_value(
    data: pd.DataFrame, column: str, *, required: bool = True
) -> str | None:
    if column not in data.columns:
        if required:
            raise ValueError(f"Flight data is missing the {column!r} column.")
        return None

    values = data[column].dropna().astype(str).str.strip().unique()
    if not required and len(values) == 0:
        return None
    if len(values) != 1 or not values[0]:
        raise ValueError(f"Each flight must have exactly one {column!r} value.")
    return values[0]


def _isa_temperature_k(altitude_m: np.ndarray) -> np.ndarray:
    troposphere_altitude = np.clip(
        altitude_m,
        0.0,
        ISA_TROPOPAUSE_ALTITUDE_M,
    )
    return (
        ISA_SEA_LEVEL_TEMPERATURE_K
        - ISA_LAPSE_RATE_K_PER_M * troposphere_altitude
    )


def _fuel_curve_description(aircraft_type: str) -> str:
    fuel_models_path = (
        Path(openap.__file__).resolve().parent / "data" / "fuel" / "fuel_models.csv"
    )
    fuel_types = set(
        pd.read_csv(fuel_models_path)["typecode"].astype(str).str.upper()
    )
    if aircraft_type.upper() in fuel_types:
        return "aircraft-specific fuel curve"
    return "generic fuel curve scaled by engine data"


def _fuel_quality_notes(
    data: pd.DataFrame,
    fuel_curve: str,
    altitude_m: np.ndarray,
) -> str:
    notes = []
    if fuel_curve != "aircraft-specific fuel curve":
        notes.append(
            "WARNING: OpenAP uses a generic fuel curve; aircraft-specific "
            "fuel accuracy is not established."
        )
    if "air_temperature" not in data.columns:
        notes.append(
            "WARNING: air_temperature is absent; the fuel model assumes "
            "International Standard Atmosphere temperature."
        )
    if "fuel_flow" in data.columns:
        notes.append(
            "The input fuel_flow is a comparison reference, not independent "
            "validation; its provenance is not established by the input file."
        )
    if "engine_type" in data.columns:
        notes.append(
            "The supplied engine_type is used as provided; its provenance "
            "is not independently verified."
        )
    if (
        "scenario" in data.columns
        and data["scenario"].nunique() == 1
        and data["scenario"].iloc[0] != "baseline"
        and np.ptp(altitude_m) < 1e-6
    ):
        notes.append(
            "WARNING: this is a fixed-altitude scenario; climb/descent "
            "transition fuel is not represented."
        )
    return (
        " ".join(notes)
        if notes
        else "No additional limitations identified by these automated checks."
    )


def _fuel_flow_at_state(
    model: FuelFlow,
    mass_kg: float,
    tas_knots: float,
    altitude_ft: float,
    vertical_speed_ft_min: float,
    acceleration_m_s2: float,
    temperature_deviation_k: float,
) -> float:
    flow = float(
        model.enroute(
            mass=mass_kg,
            tas=tas_knots,
            alt=altitude_ft,
            vs=vertical_speed_ft_min,
            acc=acceleration_m_s2,
            dT=temperature_deviation_k,
        )
    )
    if not np.isfinite(flow) or flow < 0:
        raise ValueError("OpenAP returned an invalid fuel-flow value.")
    return flow


def estimate_flight_fuel(data: pd.DataFrame) -> pd.DataFrame:
    """Estimate waypoint fuel flow and evolving mass for one flight trajectory.

    Required units are metres for altitude, metres per second for true airspeed,
    kilograms for aircraft mass, Kelvin for air temperature, and UTC timestamps.
    If air temperature is absent, the International Standard Atmosphere is used.
    """
    required = {
        "time",
        "altitude",
        "true_airspeed",
        "aircraft_mass",
        "aircraft_type",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Flight data is missing required columns: {missing}")
    if len(data) < 2:
        raise ValueError("At least two flight waypoints are required.")

    flight = data.copy()
    try:
        flight["time"] = pd.to_datetime(flight["time"], utc=True, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Flight timestamps must be valid UTC times.") from exc
    flight = flight.sort_values("time").reset_index(drop=True)
    if flight["time"].duplicated().any():
        raise ValueError("Flight timestamps must not contain duplicates.")

    altitude_m = _numeric_column(flight, "altitude")
    tas_m_s = _numeric_column(flight, "true_airspeed")
    aircraft_mass = _numeric_column(flight, "aircraft_mass")
    if np.any(altitude_m < 0):
        raise ValueError("Flight altitudes cannot be negative.")
    if np.any(tas_m_s <= 0):
        raise ValueError("True airspeed values must be positive.")
    if aircraft_mass[0] <= 0:
        raise ValueError("Initial aircraft mass must be positive.")

    aircraft_type = _single_text_value(flight, "aircraft_type").upper()
    native_aircraft = set(available_aircraft_types())
    if aircraft_type not in native_aircraft:
        raise ValueError(
            f"OpenAP has no native aircraft profile for {aircraft_type!r}. "
            "Choose a listed type; proxy aircraft are not enabled."
        )
    if (
        "engine_type" not in flight.columns
        or flight["engine_type"].isna().any()
        or flight["engine_type"].astype("string").str.strip().eq("").any()
    ):
        raise ValueError(
            "Fuel estimate unavailable: an explicit engine_type is required; "
            "OpenAP's default engine will not be assumed."
        )
    engine_type = _single_text_value(flight, "engine_type")
    try:
        model = FuelFlow(
            ac=aircraft_type,
            eng=engine_type,
            use_synonym=True,
        )
    except ValueError as exc:
        raise ValueError(
            f"Fuel estimate unavailable: OpenAP has no engine profile for "
            f"{engine_type!r} on aircraft {aircraft_type!r}."
        ) from exc

    time_seconds = (
        (flight["time"] - flight["time"].iloc[0]).dt.total_seconds().to_numpy()
    )
    interval_seconds = np.diff(time_seconds)
    if np.any(interval_seconds <= 0):
        raise ValueError("Flight timestamps must be strictly increasing.")

    altitude_ft = altitude_m * METRES_TO_FEET
    tas_knots = tas_m_s * METRES_PER_SECOND_TO_KNOTS
    vertical_speed_ft_min = np.gradient(altitude_ft, time_seconds) * 60.0
    acceleration_m_s2 = np.gradient(tas_m_s, time_seconds)

    if "air_temperature" in flight.columns:
        air_temperature_k = _numeric_column(flight, "air_temperature")
        if np.any(air_temperature_k <= 0):
            raise ValueError("Air temperatures must be positive Kelvin values.")
        temperature_deviation_k = air_temperature_k - _isa_temperature_k(altitude_m)
    else:
        temperature_deviation_k = np.zeros(len(flight), dtype=np.float64)

    estimated_mass_kg = np.empty(len(flight), dtype=np.float64)
    estimated_fuel_flow = np.empty(len(flight), dtype=np.float64)
    interval_fuel_burn_kg = np.zeros(len(flight), dtype=np.float64)
    estimated_mass_kg[0] = aircraft_mass[0]
    estimated_fuel_flow[0] = _fuel_flow_at_state(
        model,
        estimated_mass_kg[0],
        tas_knots[0],
        altitude_ft[0],
        vertical_speed_ft_min[0],
        acceleration_m_s2[0],
        temperature_deviation_k[0],
    )

    for index, duration in enumerate(interval_seconds):
        next_index = index + 1
        next_mass = estimated_mass_kg[index] - (
            estimated_fuel_flow[index] * duration
        )
        for _ in range(5):
            if next_mass <= 0:
                raise ValueError("Estimated fuel burn reduces aircraft mass to zero.")
            next_flow = _fuel_flow_at_state(
                model,
                next_mass,
                tas_knots[next_index],
                altitude_ft[next_index],
                vertical_speed_ft_min[next_index],
                acceleration_m_s2[next_index],
                temperature_deviation_k[next_index],
            )
            interval_burn = (
                estimated_fuel_flow[index] + next_flow
            ) * 0.5 * duration
            updated_mass = estimated_mass_kg[index] - interval_burn
            if abs(updated_mass - next_mass) < 1e-6:
                next_mass = updated_mass
                break
            next_mass = updated_mass

        if next_mass <= 0:
            raise ValueError("Estimated fuel burn reduces aircraft mass to zero.")
        next_flow = _fuel_flow_at_state(
            model,
            next_mass,
            tas_knots[next_index],
            altitude_ft[next_index],
            vertical_speed_ft_min[next_index],
            acceleration_m_s2[next_index],
            temperature_deviation_k[next_index],
        )
        interval_burn = (
            estimated_fuel_flow[index] + next_flow
        ) * 0.5 * duration
        estimated_mass_kg[next_index] = estimated_mass_kg[index] - interval_burn
        estimated_fuel_flow[next_index] = next_flow
        interval_fuel_burn_kg[next_index] = interval_burn

    flight["openap_fuel_flow_kg_s"] = estimated_fuel_flow
    flight["openap_aircraft_mass_kg"] = estimated_mass_kg
    flight["openap_interval_fuel_burn_kg"] = interval_fuel_burn_kg
    flight["openap_temperature_deviation_k"] = temperature_deviation_k
    flight["openap_engine"] = model.engine_type
    flight["openap_fuel_curve"] = _fuel_curve_description(aircraft_type)
    flight["openap_version"] = version("openap")
    flight["research_quality_notes"] = _fuel_quality_notes(
        flight,
        flight["openap_fuel_curve"].iloc[0],
        altitude_m,
    )
    return flight


def estimate_scenario_fuel(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate fuel use for scenario flights and compare them with baseline."""
    required = {"scenario", "flight_id", "source_flight_id"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Scenario data is missing required columns: {missing}")
    if data.empty:
        raise ValueError("Scenario data must contain flight waypoints.")
    if data[["scenario", "flight_id", "source_flight_id"]].isna().any().any():
        raise ValueError("Scenario and flight identifiers cannot be missing.")

    estimated_frames = []
    summary_rows = []
    group_columns = ["source_flight_id", "scenario", "flight_id"]
    for (source_flight_id, scenario, flight_id), flight_data in data.groupby(
        group_columns, sort=False
    ):
        estimated = estimate_flight_fuel(flight_data)
        total_fuel_kg = float(estimated["openap_interval_fuel_burn_kg"].sum())
        offset_ft = (
            _numeric_column(estimated, "altitude_offset_ft")[0]
            if "altitude_offset_ft" in estimated.columns
            else np.nan
        )
        reference_fuel_kg = np.nan
        baseline_model_error_pct = np.nan
        if scenario == "baseline" and "fuel_flow" in estimated.columns:
            source_flow = _numeric_column(estimated, "fuel_flow")
            source_fuel_kg = integrate_fuel_burn_kg(
                (estimated["time"] - estimated["time"].iloc[0])
                .dt.total_seconds()
                .to_numpy(),
                source_flow,
            )
            reference_fuel_kg = source_fuel_kg
            if source_fuel_kg > 0:
                baseline_model_error_pct = (
                    (total_fuel_kg - source_fuel_kg) / source_fuel_kg * 100.0
                )

        summary_rows.append(
            {
                "source_flight_id": source_flight_id,
                "flight_id": flight_id,
                "scenario": scenario,
                "altitude_offset_ft": offset_ft,
                "aircraft_type": _single_text_value(
                    estimated, "aircraft_type"
                ).upper(),
                "engine": estimated["openap_engine"].iloc[0],
                "fuel_curve": estimated["openap_fuel_curve"].iloc[0],
                "openap_version": estimated["openap_version"].iloc[0],
                "research_quality_notes": estimated[
                    "research_quality_notes"
                ].iloc[0],
                "waypoint_count": len(estimated),
                "estimated_fuel_burn_kg": total_fuel_kg,
                "reference_fuel_burn_kg": reference_fuel_kg,
                "baseline_model_error_pct": baseline_model_error_pct,
            }
        )
        estimated_frames.append(estimated)

    summary = pd.DataFrame(summary_rows)
    baselines = summary.loc[summary["scenario"] == "baseline"].set_index(
        "source_flight_id"
    )["estimated_fuel_burn_kg"]
    if baselines.empty:
        raise ValueError("Scenario data must include a baseline for comparison.")
    if baselines.index.duplicated().any():
        raise ValueError("Each source flight must have exactly one baseline.")
    missing_baselines = set(summary["source_flight_id"]).difference(baselines.index)
    if missing_baselines:
        raise ValueError(
            f"Missing baseline scenarios for source flights: {sorted(missing_baselines)}"
        )

    summary["additional_fuel_vs_baseline_kg"] = [
        row["estimated_fuel_burn_kg"] - baselines.loc[row["source_flight_id"]]
        for _, row in summary.iterrows()
    ]
    summary["co2_change_vs_baseline_kg"] = (
        summary["additional_fuel_vs_baseline_kg"]
        * UK_2026_AVIATION_TURBINE_FUEL_CO2_KG_PER_KG
    )
    return pd.concat(estimated_frames, ignore_index=True), summary


def _default_run_name(input_path: Path) -> str:
    if input_path.resolve() == INPUT.resolve():
        return "a350"
    stem = input_path.stem
    for suffix in ("_cocip_altitude_scenarios", "_altitude_scenarios"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT,
        help="scenario waypoint CSV (default: outputs/a350_cocip_altitude_scenarios.csv)",
    )
    parser.add_argument("--output-dir", type=Path, default=BASE / "outputs")
    parser.add_argument("--run-name", help="filename prefix for this flight's outputs")
    parser.add_argument(
        "--list-aircraft",
        action="store_true",
        help="list aircraft with native OpenAP profiles and exit",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing output files that already exist",
    )
    args = parser.parse_args()
    if args.list_aircraft:
        print("\n".join(available_aircraft_types()))
        return
    if not args.input.exists():
        sys.exit(f"Missing scenario waypoint file: {args.input}")

    try:
        run_name = validate_run_name(args.run_name or _default_run_name(args.input))
        output_waypoints = args.output_dir / f"{run_name}_openap_fuel_waypoints.csv"
        output_summary = args.output_dir / f"{run_name}_openap_fuel_summary.csv"
        prepare_output_paths(
            (output_waypoints, output_summary),
            overwrite=args.overwrite,
            protected_paths=(args.input,),
        )
    except (FileExistsError, ValueError) as exc:
        sys.exit(f"Cannot prepare output files: {exc}")

    try:
        waypoints, summary = estimate_scenario_fuel(pd.read_csv(args.input))
    except ValueError as exc:
        sys.exit(f"Cannot estimate scenario fuel: {exc}")

    waypoints.to_csv(output_waypoints, index=False)
    summary.to_csv(output_summary, index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    print(f"\nWaypoint fuel estimates written to: {output_waypoints}")
    print(f"Fuel comparison summary written to: {output_summary}")
    print(
        "Scenario changes use dynamic OpenAP fuel flow; altitude-transition "
        "fuel is included only when the input trajectory contains that climb."
    )


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

from cli_utils import prepare_output_paths, validate_run_name
from fuel_analysis import estimate_combustion_co2_kg, integrate_fuel_burn_kg

BASE = Path(__file__).resolve().parent
INPUT = BASE / "data" / "flight-cocip.csv"
OUT = BASE / "outputs"

REQUIRED = [
    "Longitude (degrees)", "Latitude (degrees)", "Altitude (feet)", "UTC time",
    "True airspeed (m s-1)", "Mach Number", "Aircraft mass (kg)",
    "Fuel mass flow rate (kg s-1)", "Overall propulsion efficiency",
    "nvPM number emissions index (kg-1)", "ICAO Aircraft Type", "Wingspan (m)",
]


def _default_run_name(input_path: Path) -> str:
    if input_path.resolve() == INPUT.resolve():
        return "a350"
    stem = input_path.stem
    if stem.endswith("_flight_clean"):
        stem = stem[: -len("_flight_clean")]
    return stem


def process_flight_csv(
    input_path: Path,
    output_dir: Path,
    *,
    run_name: str,
    flight_id: str | None = None,
    overwrite: bool = False,
    print_summary: bool = True,
) -> tuple[Path, ...]:
    """Validate a tutorial-format CSV and write a cleaned flight and plots."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    run_name = validate_run_name(run_name)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input flight CSV: {input_path}")

    raw = pd.read_csv(input_path)
    missing_cols = [column for column in REQUIRED if column not in raw.columns]
    if missing_cols:
        raise ValueError(
            "CSV schema does not match the documented flight format. "
            f"Missing columns: {missing_cols}"
        )

    aircraft_types = (
        raw["ICAO Aircraft Type"].dropna().astype(str).str.strip().unique()
    )
    if len(aircraft_types) != 1 or not aircraft_types[0]:
        raise ValueError(
            "Each input flight must contain exactly one non-empty ICAO aircraft type."
        )

    if flight_id is None:
        flight_id = (
            "A350_reference_20190105"
            if input_path.resolve() == INPUT.resolve()
            else run_name
        )

    df = raw.copy()
    df["time"] = pd.to_datetime(
        df["UTC time"], unit="s", utc=True, errors="raise"
    )
    df["altitude"] = df["Altitude (feet)"] * 0.3048

    rename = {
        "Longitude (degrees)": "longitude",
        "Latitude (degrees)": "latitude",
        "True airspeed (m s-1)": "true_airspeed",
        "Mach Number": "mach_number",
        "Aircraft mass (kg)": "aircraft_mass",
        "Fuel mass flow rate (kg s-1)": "fuel_flow",
        "Overall propulsion efficiency": "engine_efficiency",
        "nvPM number emissions index (kg-1)": "nvpm_ei_n",
    }
    df = df.rename(columns=rename)
    df["aircraft_type"] = df["ICAO Aircraft Type"].astype(str).str.strip()
    df["wingspan"] = df["Wingspan (m)"]

    clean_cols = [
        "time", "longitude", "latitude", "altitude", "true_airspeed",
        "mach_number", "aircraft_mass", "fuel_flow", "engine_efficiency",
        "nvpm_ei_n", "aircraft_type", "wingspan",
    ]
    engine_status = (
        "Engine type: not supplied; OpenAP fuel estimation is unavailable "
        "under strict compatibility rules."
    )
    if "engine_type" in df.columns:
        engine_values = df["engine_type"].astype("string").str.strip()
        engine_values = engine_values.mask(engine_values == "")
        if not engine_values.isna().any() and engine_values.nunique() == 1:
            df["engine_type"] = engine_values
            clean_cols.append("engine_type")
            engine_status = f"Engine type supplied: {engine_values.iloc[0]}"
        else:
            engine_status = (
                "Engine type: missing, incomplete, or inconsistent; OpenAP "
                "fuel estimation is unavailable under strict compatibility rules."
            )
    clean = df[clean_cols].copy().sort_values("time").reset_index(drop=True)
    if clean["time"].isna().any():
        raise ValueError("Flight timestamps cannot be missing.")
    if clean["time"].duplicated().any():
        raise ValueError("Duplicate timestamps detected; inspect the source flight.")
    required_clean = clean.drop(columns=["engine_type"], errors="ignore")
    missing_values = required_clean.isna().sum()
    missing_columns = missing_values[missing_values > 0]
    if not missing_columns.empty:
        detail = ", ".join(
            f"{column} ({count})" for column, count in missing_columns.items()
        )
        raise ValueError(f"Flight data contains missing values: {detail}")
    clean["flight_id"] = flight_id

    time_seconds = (
        (clean["time"] - clean["time"].iloc[0]).dt.total_seconds().to_numpy()
    )
    fuel_burn_kg = integrate_fuel_burn_kg(time_seconds, clean["fuel_flow"])
    combustion_co2_kg = estimate_combustion_co2_kg(fuel_burn_kg)

    output_paths = (
        output_dir / f"{run_name}_flight_clean.csv",
        output_dir / f"{run_name}_flight_summary.txt",
        output_dir / f"{run_name}_route.png",
        output_dir / f"{run_name}_altitude.png",
    )
    prepare_output_paths(
        output_paths,
        overwrite=overwrite,
        protected_paths=(input_path,),
    )

    summary = [
        f"Flight {flight_id} — processing summary",
        f"Input file: {input_path}",
        f"Rows: {len(clean)}",
        f"Start UTC: {clean.time.min()}",
        f"End UTC: {clean.time.max()}",
        f"Duration: {clean.time.max() - clean.time.min()}",
        f"Aircraft types: {sorted(clean.aircraft_type.unique().tolist())}",
        f"Altitude range (m): {clean.altitude.min():.1f} to {clean.altitude.max():.1f}",
        f"Altitude range (ft): {clean.altitude.min()/0.3048:.0f} to {clean.altitude.max()/0.3048:.0f}",
        f"Longitude range: {clean.longitude.min():.3f} to {clean.longitude.max():.3f}",
        f"Latitude range: {clean.latitude.min():.3f} to {clean.latitude.max():.3f}",
        f"Initial mass (kg): {clean.aircraft_mass.iloc[0]:.1f}",
        f"Final mass (kg): {clean.aircraft_mass.iloc[-1]:.1f}",
        f"Fuel-flow range (kg/s): {clean.fuel_flow.min():.3f} to {clean.fuel_flow.max():.3f}",
        f"Integrated fuel estimate from supplied fuel flow (kg): {fuel_burn_kg:,.1f}",
        f"Direct combustion CO2 estimate using UK 2026 factor (kg): {combustion_co2_kg:,.1f}",
        engine_status,
        "Input fuel_flow provenance is not independently verified.",
        f"Missing values: {int(clean.isna().sum().sum())}",
    ]
    clean.to_csv(output_paths[0], index=False)
    output_paths[1].write_text("\n".join(summary), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(clean.longitude, clean.latitude, marker=".", markersize=3)
    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    ax.set_title(f"Flight {flight_id} trajectory")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_paths[2], dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(clean.time, clean.altitude / 0.3048)
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Altitude (ft)")
    ax.set_title(f"Flight {flight_id} altitude")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_paths[3], dpi=200)
    plt.close(fig)

    if print_summary:
        print("\n".join(summary))
        print(f"\nOutputs written to: {output_dir}")
    return output_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT, help="source flight CSV")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--run-name", help="filename prefix for this flight's outputs")
    parser.add_argument("--flight-id", help="label used in the cleaned flight data")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing output files that already exist",
    )
    args = parser.parse_args()

    try:
        process_flight_csv(
            args.input,
            args.output_dir,
            run_name=args.run_name or _default_run_name(args.input),
            flight_id=args.flight_id,
            overwrite=args.overwrite,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        sys.exit(f"Cannot process flight: {exc}")


if __name__ == "__main__":
    main()

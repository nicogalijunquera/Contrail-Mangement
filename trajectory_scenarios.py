"""Create labelled altitude-offset variants of a cleaned flight."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from cli_utils import prepare_output_paths, validate_run_name

BASE = Path(__file__).resolve().parent
INPUT = BASE / "outputs" / "a350_flight_clean.csv"
OUTPUT = BASE / "outputs" / "a350_altitude_scenarios.csv"

FEET_TO_METRES = 0.3048
DEFAULT_OFFSETS_FT = (1000, -1000, 2000, -2000)
ALTITUDE_SCENARIOS = (
    ("baseline", 0),
    ("altitude_up_1000_ft", 1000),
    ("altitude_down_1000_ft", -1000),
    ("altitude_up_2000_ft", 2000),
    ("altitude_down_2000_ft", -2000),
)


def _scenario_specs(offsets_ft: tuple[int, ...] | list[int] | None = None):
    offsets = DEFAULT_OFFSETS_FT if offsets_ft is None else tuple(offsets_ft)
    if not offsets:
        raise ValueError("Provide at least one non-zero altitude offset.")
    if any(isinstance(offset, bool) or not isinstance(offset, (int, np.integer)) for offset in offsets):
        raise ValueError("Altitude offsets must be whole numbers of feet.")
    if any(offset == 0 for offset in offsets):
        raise ValueError("Altitude offsets must be non-zero; baseline is added automatically.")
    if len(set(offsets)) != len(offsets):
        raise ValueError("Altitude offsets must not be repeated.")

    specs = [("baseline", 0)]
    for offset in offsets:
        direction = "up" if offset > 0 else "down"
        specs.append((f"altitude_{direction}_{abs(offset)}_ft", int(offset)))
    return tuple(specs)


def create_altitude_scenarios(
    flight: pd.DataFrame,
    offsets_ft: tuple[int, ...] | list[int] | None = None,
) -> pd.DataFrame:
    """Return baseline and fixed altitude-offset copies of a cleaned flight.

    Only altitude and scenario-identification columns are changed. This does
    not recalculate aircraft performance or fuel flow.
    """
    required = {"altitude", "flight_id"}
    missing = sorted(required.difference(flight.columns))
    if missing:
        raise ValueError(f"Flight data is missing required columns: {missing}")
    if flight.empty:
        raise ValueError("Flight data must contain at least one waypoint.")
    if flight["flight_id"].isna().any():
        raise ValueError("Flight identifiers cannot be missing.")

    try:
        altitude_m = pd.to_numeric(flight["altitude"], errors="raise").to_numpy(
            dtype=np.float64
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Altitude values must be numeric metres.") from exc
    if not np.isfinite(altitude_m).all():
        raise ValueError("Altitude values must be finite.")

    scenario_frames = []
    for scenario, offset_ft in _scenario_specs(offsets_ft):
        scenario_flight = flight.copy()
        scenario_flight["source_flight_id"] = flight["flight_id"].astype(str)
        scenario_flight["flight_id"] = (
            scenario_flight["source_flight_id"] + f"__{scenario}"
        )
        scenario_flight["scenario"] = scenario
        scenario_flight["altitude_offset_ft"] = offset_ft
        scenario_flight["altitude"] = altitude_m + offset_ft * FEET_TO_METRES
        scenario_frames.append(scenario_flight)

    return pd.concat(scenario_frames, ignore_index=True)


def _default_run_name(input_path: Path) -> str:
    if input_path.resolve() == INPUT.resolve():
        return "a350"
    stem = input_path.stem
    if stem.endswith("_flight_clean"):
        stem = stem[: -len("_flight_clean")]
    return stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT, help="cleaned flight CSV")
    parser.add_argument("--output-dir", type=Path, default=INPUT.parent)
    parser.add_argument("--run-name", help="filename prefix for this flight's outputs")
    parser.add_argument(
        "--offsets-ft",
        nargs="+",
        type=int,
        default=list(DEFAULT_OFFSETS_FT),
        help="non-zero cruise altitude offsets in feet (default: 1000 -1000 2000 -2000)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing output files that already exist",
    )
    args = parser.parse_args()
    run_name = validate_run_name(args.run_name or _default_run_name(args.input))
    output_path = args.output_dir / f"{run_name}_altitude_scenarios.csv"
    if not args.input.exists():
        sys.exit(
            f"Missing cleaned flight file: {args.input}\n"
            "Run process_flight.py with this flight as input first."
        )

    flight = pd.read_csv(args.input)
    try:
        scenarios = create_altitude_scenarios(flight, args.offsets_ft)
        prepare_output_paths(
            (output_path,),
            overwrite=args.overwrite,
            protected_paths=(args.input,),
        )
    except (FileExistsError, ValueError) as exc:
        sys.exit(f"Cannot create altitude scenarios: {exc}")

    scenarios.to_csv(output_path, index=False)
    print(
        f"Generated {len(_scenario_specs(args.offsets_ft))} labelled scenarios "
        f"({len(scenarios)} waypoint rows)."
    )
    print(f"Output written to: {output_path}")
    print("No aircraft performance, fuel-flow, or climate calculations were run.")


if __name__ == "__main__":
    main()

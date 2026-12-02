"""Summarize CoCiP energy forcing across the altitude scenarios."""

import argparse
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from cli_utils import prepare_output_paths, validate_run_name

BASE = Path(__file__).resolve().parent
INPUT = BASE / "outputs" / "a350_cocip_altitude_scenarios.csv"
OUTPUT = BASE / "outputs" / "a350_cocip_scenario_ef_summary.csv"
HUMIDITY_SENSITIVITY_VALUES = (0.97, 0.98, 1.0)


def summarize_scenarios(data: pd.DataFrame) -> pd.DataFrame:
    """Return scenario totals and changes from baseline.

    Percentage changes are undefined when baseline energy forcing is zero; in
    that case the absolute difference remains available and percentages are NaN.
    """
    required = {"scenario", "altitude_offset_ft", "ef"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Scenario output is missing required columns: {missing}")
    if data.empty:
        raise ValueError("Scenario output must contain waypoint rows.")

    data = data.loc[:, ["scenario", "altitude_offset_ft", "ef"]].copy()
    data["altitude_offset_ft"] = pd.to_numeric(
        data["altitude_offset_ft"], errors="raise"
    )
    data["ef"] = pd.to_numeric(data["ef"], errors="raise")
    if data["scenario"].isna().any():
        raise ValueError("Scenario labels cannot be missing.")
    if not np.isfinite(data["altitude_offset_ft"]).all():
        raise ValueError("Altitude offsets must be finite.")
    if not np.isfinite(data["ef"]).all():
        raise ValueError(
            "Energy forcing contains missing or non-finite values; "
            "cannot calculate complete scenario totals."
        )

    scenario_order = data["scenario"].drop_duplicates().tolist()
    if "baseline" not in scenario_order:
        raise ValueError("Scenario output must include a baseline.")
    scenario_order = ["baseline"] + [
        scenario for scenario in scenario_order if scenario != "baseline"
    ]

    totals = {}
    offsets_by_scenario = {}
    counts_by_scenario = {}
    for scenario in scenario_order:
        scenario_data = data[data["scenario"] == scenario]
        offsets = scenario_data["altitude_offset_ft"].unique()
        if len(offsets) != 1:
            raise ValueError(
                f"Scenario {scenario!r} must have exactly one altitude offset."
            )
        if scenario == "baseline" and offsets[0] != 0:
            raise ValueError("The baseline scenario must use a zero-foot offset.")
        name_match = re.fullmatch(r"altitude_(up|down)_(\d+)_ft", str(scenario))
        if name_match:
            magnitude = int(name_match.group(2))
            named_offset = magnitude if name_match.group(1) == "up" else -magnitude
            if offsets[0] != named_offset:
                raise ValueError(
                    f"Scenario {scenario!r} must use offset {named_offset} ft."
                )
        totals[scenario] = float(scenario_data["ef"].sum())
        offsets_by_scenario[scenario] = float(offsets[0])
        counts_by_scenario[scenario] = len(scenario_data)

    if len(set(counts_by_scenario.values())) != 1:
        raise ValueError("Every scenario must contain the same number of waypoints.")

    baseline_total = totals["baseline"]
    rows = []
    for scenario in scenario_order:
        total_ef = totals[scenario]
        absolute_change = total_ef - baseline_total
        rows.append(
            {
                "scenario": scenario,
                "altitude_offset_ft": offsets_by_scenario[scenario],
                "waypoint_count": counts_by_scenario[scenario],
                "total_ef_j": total_ef,
                "change_from_baseline_j": absolute_change,
                "change_from_baseline_pct": (
                    absolute_change / abs(baseline_total) * 100.0
                    if baseline_total != 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_humidity_sensitivity(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize scenario energy forcing separately for each humidity setting."""
    if "rhi_adj" not in data.columns:
        raise ValueError("Sensitivity output is missing the 'rhi_adj' column.")

    adjustments = pd.to_numeric(data["rhi_adj"], errors="raise")
    if not np.isfinite(adjustments).all():
        raise ValueError("Humidity adjustment values must be finite.")
    found_adjustments = set(adjustments.unique())
    if found_adjustments != set(HUMIDITY_SENSITIVITY_VALUES):
        raise ValueError(
            f"Expected humidity adjustments {HUMIDITY_SENSITIVITY_VALUES}; "
            f"found {sorted(found_adjustments)}."
        )

    summaries = []
    for rhi_adj in HUMIDITY_SENSITIVITY_VALUES:
        setting_data = data.loc[adjustments == rhi_adj].drop(columns="rhi_adj")
        summary = summarize_scenarios(setting_data)
        summary.insert(0, "rhi_adj", rhi_adj)
        summaries.append(summary)
    return pd.concat(summaries, ignore_index=True)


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
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=BASE / "outputs")
    parser.add_argument("--run-name", help="filename prefix for this flight's outputs")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing output files that already exist",
    )
    args = parser.parse_args()
    if not args.input.exists():
        sys.exit(
            f"Missing CoCiP scenario output: {args.input}\n"
            "Run run_cocip.py --scenarios first."
        )

    try:
        run_name = validate_run_name(args.run_name or _default_run_name(args.input))
        output = args.output_dir / f"{run_name}_cocip_scenario_ef_summary.csv"
        prepare_output_paths(
            (output,),
            overwrite=args.overwrite,
            protected_paths=(args.input,),
        )
        summary = summarize_scenarios(pd.read_csv(args.input))
    except (FileExistsError, ValueError) as exc:
        sys.exit(f"Cannot summarize CoCiP scenarios: {exc}")

    summary.to_csv(output, index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    print(f"\nEnergy-forcing summary written to: {output}")
    print("Energy forcing is a CoCiP model output, not a fuel-penalty estimate.")


if __name__ == "__main__":
    main()

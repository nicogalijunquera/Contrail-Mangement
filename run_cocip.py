"""Run CoCiP for a flight using local or automatically retrieved ERA5 files."""

import argparse
from pathlib import Path
import re
import sys

import cfgrib
import numpy as np
import pandas as pd
import pycontrails
import xarray as xr
from pycontrails import Flight, MetDataset
from pycontrails.models.cocip import Cocip
from pycontrails.models.humidity_scaling import ConstantHumidityScaling
from analyze_cocip_scenarios import (
    HUMIDITY_SENSITIVITY_VALUES,
    summarize_humidity_sensitivity,
)
from cli_utils import file_sha256, prepare_output_paths, validate_run_name
from era5_download import default_weather_cache_dir, download_era5_for_flight

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"

PRESSURE_GRIB = DATA / "era5_pressure_9415882a683fe0a0262c.grib"
RADIATION_GRIB = DATA / "era5_radiation_72431e61ffbf05955ff8.grib"
FLIGHT_CSV = OUT / "a350_flight_clean.csv"
SCENARIO_CSV = OUT / "a350_altitude_scenarios.csv"

REQUESTED_TIMES = pd.date_range("2019-01-05 01:00", "2019-01-05 15:00", freq="h")
MET_VARIABLES = {
    "t": "air_temperature",
    "q": "specific_humidity",
    "u": "eastward_wind",
    "v": "northward_wind",
    "w": "lagrangian_tendency_of_air_pressure",
    "ciwc": "specific_cloud_ice_water_content",
}
RADIATION_VARIABLES = {
    "tsr": "top_net_solar_radiation",
    "ttr": "top_net_thermal_radiation",
}
MET_DATASET_ATTRS = {
    "provider": "ECMWF",
    "dataset": "ERA5",
    "product": "reanalysis",
}
GRIB_CHUNKS = {
    "time": 1,
    "step": 1,
    "isobaricInhPa": 1,
    "latitude": 70,
    "longitude": 180,
}


def _find_dataset(datasets: list[xr.Dataset], required: set[str], path: Path) -> xr.Dataset:
    matches = [ds for ds in datasets if required.issubset(ds.data_vars)]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one GRIB dataset with variables {sorted(required)} in "
            f"{path.name}; found {len(matches)}."
        )
    return matches[0]


def _open_grib_sources(
    paths: list[Path],
    required: set[str],
    opened_datasets: list[xr.Dataset],
    *,
    chunks: dict[str, int] | None = None,
) -> xr.Dataset:
    """Open and combine same-grid GRIB files covering separate dates."""
    sources = []
    for path in paths:
        datasets = cfgrib.open_datasets(
            str(path),
            backend_kwargs={"indexpath": ""},
            chunks=chunks,
        )
        opened_datasets.extend(datasets)
        sources.append(_find_dataset(datasets, required, path))

    if not sources:
        raise ValueError("At least one ERA5 GRIB file is required.")
    if len(sources) == 1:
        return sources[0]
    return xr.concat(
        sources,
        dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="exact",
    ).sortby("time")


def prepare_radiation_dataset(
    source: xr.Dataset,
    requested_times: pd.DatetimeIndex = REQUESTED_TIMES,
) -> xr.Dataset:
    """Select complete ERA5 radiation grids by valid time and rename variables."""
    required = set(RADIATION_VARIABLES)
    missing = required.difference(source.data_vars)
    if missing:
        raise ValueError(f"Radiation GRIB is missing variables: {sorted(missing)}")
    if "valid_time" not in source.coords:
        raise ValueError("Radiation GRIB must contain a valid_time coordinate.")
    if not {"time", "step"}.issubset(source["valid_time"].dims):
        raise ValueError("Radiation valid_time must identify forecast time and step.")

    valid_time = source["valid_time"].values
    requested = requested_times.to_numpy(dtype="datetime64[ns]")
    selected: dict[str, np.ndarray] = {}

    for source_name, target_name in RADIATION_VARIABLES.items():
        variable = source[source_name]
        if variable.attrs.get("units") != "J m**-2":
            raise ValueError(
                f"Expected {source_name} units 'J m**-2'; "
                f"found {variable.attrs.get('units')!r}."
            )

        source_values = variable.to_numpy()
        grids = []
        for timestamp in requested:
            indices = np.argwhere(valid_time == timestamp)
            complete_grids = []
            for time_index, step_index in indices:
                grid = source_values[int(time_index), int(step_index)]
                if np.isfinite(grid).all():
                    complete_grids.append(grid)
            if len(complete_grids) != 1:
                raise ValueError(
                    f"Expected one complete {source_name} grid at {timestamp}; "
                    f"found {len(complete_grids)}."
                )
            grids.append(complete_grids[0])

        selected[target_name] = np.stack(grids)

    radiation = xr.Dataset(
        {
            name: (
                ("time", "level", "latitude", "longitude"),
                values[:, np.newaxis, :, :],
            )
            for name, values in selected.items()
        },
        coords={
            "time": requested,
            "level": np.array([-1], dtype=np.float64),
            "latitude": source["latitude"].values,
            "longitude": source["longitude"].values,
        },
    )
    for source_name, target_name in RADIATION_VARIABLES.items():
        radiation[target_name].attrs = dict(source[source_name].attrs)

    return radiation.sortby(["time", "level", "latitude", "longitude"]).transpose(
        "longitude", "latitude", "level", "time"
    )


def prepare_pressure_dataset(
    pressure: xr.Dataset,
    requested_times: pd.DatetimeIndex = REQUESTED_TIMES,
) -> xr.Dataset:
    """Validate and select ERA5 pressure fields for every requested hour."""
    required = set(MET_VARIABLES)
    missing = required.difference(pressure.data_vars)
    if missing:
        raise ValueError(f"Pressure-level GRIB is missing variables: {sorted(missing)}")
    met = pressure[list(MET_VARIABLES)]
    pressure_extra_coords = [
        name for name in met.coords if name not in met.dims
    ]
    met = met.drop_vars(pressure_extra_coords)
    met = met.rename(
        {
            "isobaricInhPa": "level",
            **MET_VARIABLES,
        }
    ).sortby(["time", "level", "latitude", "longitude"]).transpose(
        "longitude", "latitude", "level", "time"
    )
    met = met.sel(
        time=slice(requested_times[0].to_datetime64(), requested_times[-1].to_datetime64())
    )

    actual_times = pd.DatetimeIndex(met["time"].values)
    if not actual_times.equals(requested_times):
        raise ValueError(
            "Pressure-level data must cover every requested hour from "
            f"{requested_times[0]} to {requested_times[-1]}."
        )
    return met


def _weather_quality_notes(
    pressure_source: xr.Dataset,
) -> list[str]:
    notes = [
        "Atmosphere compatibility: required pressure/radiation variables, "
        "radiation units, complete valid-time grids, and requested hourly "
        "coverage passed the run checks.",
        "Atmosphere provenance: input filenames and acquisition method are "
        "recorded; manually supplied file provenance is not independently verified.",
    ]
    pressure_levels = pressure_source.coords.get(
        "isobaricInhPa", pressure_source.coords.get("level")
    )
    if pressure_levels is not None:
        levels = np.asarray(pressure_levels.values, dtype=np.float64)
        if np.any(levels < 54.75):
            notes.append(
                "WARNING: pressure data include levels below 54.75 hPa. "
                "pycontrails notes disagreement in its ISA altitude conversion "
                "above 20,000 m; this concerns upper-grid levels, not necessarily "
                "the aircraft altitude."
            )
    return notes


def _flight_from_data(data: pd.DataFrame, source_name: str) -> Flight:
    """Validate a cleaned flight table and convert it to a CoCiP Flight."""
    data = data.copy()
    required = {
        "time",
        "longitude",
        "latitude",
        "altitude",
        "true_airspeed",
        "mach_number",
        "aircraft_mass",
        "fuel_flow",
        "engine_efficiency",
        "nvpm_ei_n",
        "flight_id",
        "aircraft_type",
        "wingspan",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"{source_name} is missing required flight columns: {sorted(missing)}"
        )

    data["time"] = pd.to_datetime(data["time"], utc=True).dt.tz_localize(None)
    data["nvpm_ei_n"] = pd.to_numeric(data["nvpm_ei_n"], errors="raise").astype(
        np.float64
    )
    if data["time"].duplicated().any():
        raise ValueError(f"{source_name} contains duplicate timestamps.")
    if data["flight_id"].nunique(dropna=False) != 1:
        raise ValueError(f"{source_name} must contain exactly one flight identifier.")
    return Flight(data)


def load_reference_flight(path: Path = FLIGHT_CSV) -> Flight:
    """Load the validated, cleaned reference flight."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cleaned flight file: {path}. Run process_flight.py first."
        )
    return _flight_from_data(pd.read_csv(path), str(path))


def load_scenario_flights(
    path: Path = SCENARIO_CSV,
) -> list[tuple[str, int, Flight]]:
    """Load a baseline and any number of matching altitude-offset flights."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing altitude scenarios file: {path}. "
            "Run trajectory_scenarios.py first."
        )
    data = pd.read_csv(path)
    scenario_columns = {
        "scenario",
        "altitude_offset_ft",
        "flight_id",
        "source_flight_id",
    }
    if not scenario_columns.issubset(data.columns):
        raise ValueError(
            "Scenario CSV must contain scenario, offset, flight_id, and "
            "source_flight_id columns."
        )
    if data["scenario"].isna().any():
        raise ValueError("Scenario labels cannot be missing.")
    scenario_order = data["scenario"].astype(str).drop_duplicates().tolist()
    if scenario_order.count("baseline") != 1:
        raise ValueError("Scenario CSV must contain exactly one baseline scenario.")
    if scenario_order[0] != "baseline":
        raise ValueError("The baseline scenario must be the first scenario in the CSV.")

    loaded = []
    waypoint_counts = set()
    baseline_times = None
    source_flight_ids = set()
    for scenario in scenario_order:
        scenario_data = data[data["scenario"] == scenario].copy()
        offsets = pd.to_numeric(
            scenario_data["altitude_offset_ft"], errors="raise"
        ).unique()
        if len(offsets) != 1 or not np.isfinite(offsets[0]):
            raise ValueError(
                f"Scenario {scenario!r} must have one finite altitude offset."
            )
        offset_ft = float(offsets[0])
        if not offset_ft.is_integer():
            raise ValueError(f"Scenario {scenario!r} offset must be a whole number of feet.")
        if scenario == "baseline" and offset_ft != 0:
            raise ValueError("The baseline scenario must use a zero-foot offset.")
        name_match = re.fullmatch(r"altitude_(up|down)_(\d+)_ft", scenario)
        if name_match:
            magnitude = int(name_match.group(2))
            named_offset = magnitude if name_match.group(1) == "up" else -magnitude
            if offset_ft != named_offset:
                raise ValueError(
                    f"Scenario {scenario!r} must use offset {named_offset} ft."
                )
        if scenario_data["flight_id"].nunique() != 1:
            raise ValueError(
                f"Scenario {scenario!r} must contain exactly one flight identifier."
            )
        if scenario_data["source_flight_id"].nunique() != 1:
            raise ValueError(
                f"Scenario {scenario!r} must contain exactly one source flight."
            )
        source_flight_ids.update(scenario_data["source_flight_id"].dropna().unique())
        times = pd.to_datetime(scenario_data["time"], utc=True, errors="raise")
        if times.isna().any():
            raise ValueError(f"Scenario {scenario!r} contains missing timestamps.")
        time_signature = tuple(times.astype("int64"))
        if baseline_times is None and scenario == "baseline":
            baseline_times = time_signature
        elif baseline_times is not None and time_signature != baseline_times:
            raise ValueError("Every scenario must use the same waypoint timestamps.")
        waypoint_counts.add(len(scenario_data))
        loaded.append(
            (
                scenario,
                int(offset_ft),
                _flight_from_data(scenario_data, f"Scenario {scenario!r}"),
            )
        )

    if len(source_flight_ids) != 1 or None in source_flight_ids:
        raise ValueError("All scenarios must belong to exactly one source flight.")
    if len(waypoint_counts) != 1:
        raise ValueError("Every scenario must contain the same number of waypoints.")
    return loaded


def _indicator_summary(data: pd.DataFrame) -> list[str]:
    persistent = data["persistent_1"]
    blank_sac_zero = int(data.loc[persistent.isna(), "sac"].eq(0).sum())
    return [
        f"Output indicator sac == 1: {int(data['sac'].eq(1).sum())} "
        f"of {len(data)} waypoints.",
        f"Output indicator persistent_1 == 1: {int(persistent.eq(1).sum())} "
        f"of {int(persistent.notna().sum())} non-missing values "
        f"({int(persistent.isna().sum())} blank values; "
        f"{blank_sac_zero} coincide with sac == 0).",
        f"Output indicator cocip == 1: {int(data['cocip'].eq(1).sum())} "
        f"of {len(data)} waypoints.",
    ]


def _evaluate_cocip(
    met: MetDataset,
    rad: MetDataset,
    source: Flight | list[Flight],
    rhi_adj: float,
    max_age_hours: int = 10,
) -> Flight | list[Flight]:
    model = Cocip(
        met=met,
        rad=rad,
        humidity_scaling=ConstantHumidityScaling(rhi_adj=rhi_adj),
        max_age=np.timedelta64(max_age_hours, "h"),
        compute_tau_cirrus_in_model_init=False,
        verbose_outputs=True,
    )
    return model.eval(source=source)


def requested_times_for_flight(
    flight_data: pd.DataFrame,
    max_age_hours: int = 10,
) -> pd.DatetimeIndex:
    """Return hourly ERA5 times from flight start through contrail-age coverage."""
    if "time" not in flight_data.columns:
        raise ValueError("Flight data is missing the 'time' column.")
    if max_age_hours <= 0:
        raise ValueError("Maximum contrail age must be a positive number of hours.")

    times = pd.to_datetime(flight_data["time"], utc=True, errors="raise")
    if times.empty or times.isna().any():
        raise ValueError("Flight timestamps must be present and valid.")
    start = times.min().floor("h").tz_localize(None)
    end = (
        times.max() + pd.Timedelta(hours=max_age_hours)
    ).ceil("h").tz_localize(None)
    return pd.date_range(start, end, freq="h")


def _default_run_name(input_path: Path) -> str:
    if input_path.resolve() in {FLIGHT_CSV.resolve(), SCENARIO_CSV.resolve()}:
        return "a350"
    stem = input_path.stem
    for suffix in ("_cocip_altitude_scenarios", "_altitude_scenarios", "_flight_clean"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def _output_paths(
    output_dir: Path,
    run_name: str,
    *,
    scenarios: bool,
    humidity_sensitivity: bool,
) -> tuple[Path, ...]:
    if humidity_sensitivity:
        return (
            output_dir / f"{run_name}_cocip_humidity_sensitivity.csv",
            output_dir / f"{run_name}_cocip_humidity_sensitivity_summary.txt",
            output_dir / f"{run_name}_cocip_humidity_sensitivity_ef.csv",
        )
    if scenarios:
        return (
            output_dir / f"{run_name}_cocip_altitude_scenarios.csv",
            output_dir / f"{run_name}_cocip_scenario_summary.txt",
        )
    return (
        output_dir / f"{run_name}_cocip_baseline_flight.csv",
        output_dir / f"{run_name}_cocip_baseline_summary.txt",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--scenarios",
        action="store_true",
        help="run CoCiP for the baseline and supplied altitude-offset scenarios",
    )
    run_mode.add_argument(
        "--humidity-sensitivity",
        action="store_true",
        help=(
            "run all altitude scenarios with rhi_adj values 0.97, 0.98, and 1.00"
        ),
    )
    parser.add_argument("--flight-csv", type=Path, default=FLIGHT_CSV)
    parser.add_argument("--scenario-csv", type=Path, default=SCENARIO_CSV)
    parser.add_argument(
        "--download-weather",
        action="store_true",
        help="download missing ERA5 files from CDS and reuse cached files",
    )
    parser.add_argument(
        "--weather-cache-dir",
        type=Path,
        default=default_weather_cache_dir(),
        help="directory for cached ERA5 GRIB files",
    )
    parser.add_argument(
        "--pressure-grib",
        type=Path,
        help="local pressure GRIB; with --download-weather, skips its download",
    )
    parser.add_argument(
        "--radiation-grib",
        type=Path,
        help="local radiation GRIB; with --download-weather, skips its download",
    )
    parser.add_argument(
        "--interpolated-pressure",
        type=Path,
        action="append",
        help="unsupported: strict mode requires original hourly pressure fields",
    )
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--run-name", help="filename prefix for this flight's outputs")
    parser.add_argument("--rhi-adj", type=float, default=0.98)
    parser.add_argument("--max-contrail-age-hours", type=int, default=10)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing output files that already exist",
    )
    args = parser.parse_args()
    scenario_mode = args.scenarios or args.humidity_sensitivity
    flight_path = args.scenario_csv if scenario_mode else args.flight_csv
    if args.download_weather and (
        args.pressure_grib is not None and args.radiation_grib is not None
    ):
        parser.error(
            "With --download-weather, supply at most one manual weather GRIB; "
            "otherwise omit --download-weather."
        )
    if args.interpolated_pressure:
        parser.error(
            "Interpolated pressure is not supported in strict mode. Supply "
            "complete hourly pressure data; experimental approximations are "
            "not enabled."
        )
    if not flight_path.exists():
        sys.exit(f"Missing flight/scenario input file: {flight_path}")

    pressure_datasets = []
    radiation_datasets = []
    try:
        if args.max_contrail_age_hours <= 0:
            raise ValueError("Maximum contrail age must be a positive number of hours.")
        if not np.isfinite(args.rhi_adj) or args.rhi_adj <= 0:
            raise ValueError("Humidity adjustment must be finite and positive.")

        scenario_flights = (
            load_scenario_flights(flight_path) if scenario_mode else None
        )
        source = None if scenario_mode else load_reference_flight(flight_path)
        flight_data = (
            scenario_flights[0][2].to_dataframe()
            if scenario_mode
            else source.to_dataframe()
        )
        requested_times = requested_times_for_flight(
            flight_data,
            max_age_hours=args.max_contrail_age_hours,
        )
        if args.download_weather:
            pressure_files = (
                [args.pressure_grib] if args.pressure_grib is not None else []
            )
            radiation_files = (
                [args.radiation_grib] if args.radiation_grib is not None else []
            )
            weather_area = None
        else:
            pressure_path = args.pressure_grib or PRESSURE_GRIB
            radiation_path = args.radiation_grib or RADIATION_GRIB
            pressure_files = [pressure_path]
            radiation_files = [radiation_path]
            weather_area = None

        run_name = validate_run_name(
            args.run_name or _default_run_name(flight_path)
        )
        output_paths = _output_paths(
            args.output_dir,
            run_name,
            scenarios=args.scenarios,
            humidity_sensitivity=args.humidity_sensitivity,
        )
        prepare_output_paths(
            output_paths,
            overwrite=args.overwrite,
            protected_paths=[flight_path],
        )

        if args.download_weather:
            print(
                "Checking the ERA5 cache and requesting missing CDS data...",
                flush=True,
            )
            downloads = download_era5_for_flight(
                flight_data,
                requested_times,
                args.weather_cache_dir,
                download_pressure=args.pressure_grib is None,
                download_radiation=args.radiation_grib is None,
            )
            pressure_files.extend(downloads.pressure_files)
            radiation_files.extend(downloads.radiation_files)
            weather_area = downloads.area

        required_files = [
            *pressure_files,
            *radiation_files,
            flight_path,
        ]
        missing_files = [path for path in required_files if not path.exists()]
        if missing_files:
            missing_text = "\n".join(str(path) for path in missing_files)
            raise FileNotFoundError(
                f"Required input files are missing:\n{missing_text}"
            )
        prepare_output_paths(
            output_paths,
            overwrite=args.overwrite,
            protected_paths=required_files,
        )

        print("Opening ERA5 inputs with chunked reads...", flush=True)
        pressure_source = _open_grib_sources(
            pressure_files,
            set(MET_VARIABLES),
            pressure_datasets,
            chunks=GRIB_CHUNKS,
        )
        print("Pressure-level GRIB opened.", flush=True)
        radiation_source = _open_grib_sources(
            radiation_files,
            set(RADIATION_VARIABLES),
            radiation_datasets,
        )
        print("Radiation GRIB opened.", flush=True)
        print("Preparing pressure-level fields...", flush=True)
        met_data = prepare_pressure_dataset(
            pressure_source,
            requested_times,
        )
        print("Preparing valid-time radiation fields...", flush=True)
        radiation_data = prepare_radiation_dataset(
            radiation_source,
            requested_times,
        )
        print("Creating CoCiP datasets and flight...", flush=True)
        met = MetDataset(met_data, copy=False, attrs=MET_DATASET_ATTRS)
        rad = MetDataset(radiation_data, copy=False, attrs=MET_DATASET_ATTRS)
        if scenario_mode:
            scenario_count = len(scenario_flights)
            waypoint_count = len(scenario_flights[0][2])
            print(
                f"Prepared {scenario_count} scenario flights with "
                f"{waypoint_count} waypoints each.",
                flush=True,
            )
        else:
            print(
                f"Prepared {len(met.data.time)} hourly meteorology fields and "
                f"{len(rad.data.time)} hourly radiation fields for "
                f"{len(source)} flight waypoints.",
                flush=True,
            )

        pressure_file_summary = ", ".join(
            str(path) for path in pressure_files
        )
        radiation_file_summary = ", ".join(
            str(path) for path in radiation_files
        )
        if args.download_weather:
            automatic_datasets = []
            supplied_datasets = []
            if args.pressure_grib is None:
                automatic_datasets.append("pressure")
            else:
                supplied_datasets.append("pressure")
            if args.radiation_grib is None:
                automatic_datasets.append("radiation")
            else:
                supplied_datasets.append("radiation")
            acquisition_summary = (
                f"CDS API/cache for {', '.join(automatic_datasets)}"
            )
            if supplied_datasets:
                acquisition_summary += (
                    f"; supplied local {', '.join(supplied_datasets)}"
                )
        else:
            acquisition_summary = "local GRIB files"
        common_summary = [
            f"Flight/scenario input: {flight_path.name}",
            f"Flight/scenario SHA-256: {file_sha256(flight_path)}",
            f"Python version: {sys.version.split()[0]}",
            f"NumPy version: {np.__version__}",
            f"pandas version: {pd.__version__}",
            f"pycontrails version: {pycontrails.__version__}",
            f"ERA5 acquisition: {acquisition_summary}",
            f"Pressure-level file(s): {pressure_file_summary}",
            "Pressure-level SHA-256: "
            + ", ".join(file_sha256(path) for path in pressure_files),
            "Pressure interpolation: disabled in strict mode",
            f"Radiation file(s): {radiation_file_summary}",
            "Radiation SHA-256: "
            + ", ".join(file_sha256(path) for path in radiation_files),
            "Requested ERA5 coverage (UTC): "
            f"{requested_times[0]} to {requested_times[-1]} hourly",
            f"Maximum contrail age: {args.max_contrail_age_hours} hours",
            "These are research model outputs, not certified operational predictions.",
            "Analysis status:",
            "- Contrail modelling: evaluated with CoCiP for this run.",
            "- Aircraft fuel/CO2 performance: not evaluated by this command; "
            "run the separate fuel estimator with a supported aircraft and an "
            "explicit engine_type.",
        ]
        if args.download_weather:
            common_summary.insert(
                3,
                f"ERA5 cache directory: {args.weather_cache_dir}",
            )
            common_summary.insert(
                4,
                f"CDS request area (north, west, south, east): {weather_area}",
            )
        if not args.humidity_sensitivity:
            common_summary.insert(
                -2,
                f"Humidity scaling: ConstantHumidityScaling(rhi_adj={args.rhi_adj:g})",
            )
        quality_notes = [
            "Research quality and compatibility notes:",
            *[
                f"- {note}"
                for note in _weather_quality_notes(
                    pressure_source,
                )
            ],
        ]
        common_summary.extend(quality_notes)

        if args.humidity_sensitivity:
            sensitivity_frames = []
            for rhi_adj in HUMIDITY_SENSITIVITY_VALUES:
                print(
                    f"Running all altitude scenarios with rhi_adj={rhi_adj:g}...",
                    flush=True,
                )
                fresh_scenarios = load_scenario_flights(flight_path)
                source = [flight for _, _, flight in fresh_scenarios]
                result = _evaluate_cocip(
                    met,
                    rad,
                    source,
                    rhi_adj,
                    max_age_hours=args.max_contrail_age_hours,
                )
                if not isinstance(result, list) or len(result) != len(fresh_scenarios):
                    raise TypeError(
                        "CoCiP did not return one result per input scenario "
                        f"for rhi_adj={rhi_adj:g}."
                    )
                for (scenario, offset_ft, _), scenario_result in zip(
                    fresh_scenarios, result
                ):
                    frame = scenario_result.to_dataframe()
                    frame["scenario"] = scenario
                    frame["altitude_offset_ft"] = offset_ft
                    frame["rhi_adj"] = rhi_adj
                    sensitivity_frames.append(frame)

            result_data = pd.concat(sensitivity_frames, ignore_index=True)
            ef_summary = summarize_humidity_sensitivity(result_data)
            summary = [
                f"CoCiP humidity-scaling sensitivity - {flight_path.stem}",
                *common_summary,
                "Humidity settings: 0.97 (installed pycontrails default), "
                "0.98 (tutorial-style run), and 1.00 (no humidity adjustment).",
                "Altitude offsets are geometry-only; aircraft performance and "
                "fuel-flow values are copied unchanged from the input flight.",
                "Energy-forcing changes are relative to the baseline at the same "
                "humidity setting.",
                "",
                ef_summary.to_string(index=False, float_format=lambda value: f"{value:.6g}"),
            ]
            ef_summary.to_csv(output_paths[2], index=False)
            output_csv, output_summary = output_paths[:2]
        elif args.scenarios:
            source = [flight for _, _, flight in scenario_flights]
            print("Running CoCiP scenario comparison...", flush=True)
            result = _evaluate_cocip(
                met,
                rad,
                source,
                rhi_adj=args.rhi_adj,
                max_age_hours=args.max_contrail_age_hours,
            )
            if not isinstance(result, list) or len(result) != len(scenario_flights):
                raise TypeError("CoCiP did not return one result per input scenario.")
            scenario_frames = []
            summary = [
                f"CoCiP altitude scenario comparison - {flight_path.stem}",
                *common_summary,
                "Altitude offsets are geometry-only; aircraft performance and "
                "fuel-flow values are copied unchanged from the input flight.",
            ]
            for (scenario, offset_ft, _), scenario_result in zip(
                scenario_flights, result
            ):
                frame = scenario_result.to_dataframe()
                frame["scenario"] = scenario
                frame["altitude_offset_ft"] = offset_ft
                scenario_frames.append(frame)
                summary.append(f"\n{scenario} ({offset_ft:+d} ft):")
                summary.extend(_indicator_summary(frame))

            result_data = pd.concat(scenario_frames, ignore_index=True)
            output_csv, output_summary = output_paths
        else:
            print("Running CoCiP baseline...", flush=True)
            result = _evaluate_cocip(
                met,
                rad,
                source,
                rhi_adj=args.rhi_adj,
                max_age_hours=args.max_contrail_age_hours,
            )
            if not isinstance(result, Flight):
                raise TypeError("CoCiP did not return one result for the baseline flight.")
            result_data = result.to_dataframe()
            summary = [
                f"CoCiP baseline - {flight_path.stem}",
                f"Flight waypoints: {len(result)}",
                f"Flight start UTC: {result['time'].min()}",
                f"Flight end UTC: {result['time'].max()}",
                *common_summary,
                "This is a model output, not a certified operational prediction.",
                *_indicator_summary(result_data),
                "See the CSV for all per-waypoint CoCiP fields.",
            ]
            output_csv, output_summary = output_paths

        result_data.to_csv(output_csv, index=False)
        output_summary.write_text("\n".join(summary), encoding="utf-8")
        print("\n".join(summary), flush=True)
        print(f"Flight output written to: {output_csv}", flush=True)
        if args.humidity_sensitivity:
            print(
                f"Energy-forcing summary written to: {output_paths[2]}",
                flush=True,
            )
        print(f"Run summary written to: {output_summary}", flush=True)
    except (FileExistsError, FileNotFoundError, ValueError, TypeError) as exc:
        sys.exit(f"Cannot run CoCiP: {exc}")
    finally:
        for dataset in pressure_datasets + radiation_datasets:
            dataset.close()


if __name__ == "__main__":
    main()

"""Download and cache the ERA5 fields required by the CoCiP runner."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Protocol

import numpy as np
import pandas as pd

PRESSURE_DATASET = "reanalysis-era5-pressure-levels"
RADIATION_DATASET = "reanalysis-era5-single-levels"
PRESSURE_VARIABLES = (
    "temperature",
    "specific_humidity",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "specific_cloud_ice_water_content",
)
RADIATION_VARIABLES = (
    "top_net_solar_radiation",
    "top_net_thermal_radiation",
)
PRESSURE_LEVELS = tuple(
    str(level)
    for level in (
        1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700, 650,
        600, 550, 500, 450, 400, 350, 300, 250, 225, 200, 175, 150, 125,
        100, 70, 50, 30, 20, 10, 7, 5, 3, 2, 1,
    )
)
DEFAULT_AREA_BUFFER_DEGREES = 15.0


class CDSRetriever(Protocol):
    def retrieve(
        self,
        name: str,
        request: dict[str, object],
        target: str,
    ) -> object: ...


@dataclass(frozen=True)
class Era5Downloads:
    pressure_files: tuple[Path, ...]
    radiation_files: tuple[Path, ...]
    area: tuple[float, float, float, float]


def default_weather_cache_dir() -> Path:
    """Return a cache location outside the project directory."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "A350_Contrail_Starter" / "weather_cache"
    return Path.home() / ".cache" / "a350_contrail_starter" / "weather_cache"


def _utc_naive_times(requested_times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    times = pd.DatetimeIndex(pd.to_datetime(requested_times, utc=True))
    if times.empty or times.hasnans:
        raise ValueError("ERA5 requests need at least one valid UTC time.")
    times = times.tz_localize(None)
    if not times.equals(times.floor("h")):
        raise ValueError("ERA5 request times must be aligned to whole hours.")
    if len(times) > 1 and not times.is_monotonic_increasing:
        raise ValueError("ERA5 request times must be in increasing order.")
    return times


def cds_area_for_flight(
    flight_data: pd.DataFrame,
    buffer_degrees: float = DEFAULT_AREA_BUFFER_DEGREES,
) -> tuple[float, float, float, float]:
    """Build a buffered CDS area in north, west, south, east order."""
    if not np.isfinite(buffer_degrees) or buffer_degrees < 0:
        raise ValueError("Weather area buffer must be finite and non-negative.")
    missing = {"latitude", "longitude"}.difference(flight_data.columns)
    if missing:
        raise ValueError(f"Flight data is missing coordinates: {sorted(missing)}")

    latitude = pd.to_numeric(flight_data["latitude"], errors="raise").to_numpy(
        dtype=np.float64
    )
    longitude = pd.to_numeric(flight_data["longitude"], errors="raise").to_numpy(
        dtype=np.float64
    )
    if (
        latitude.size == 0
        or not np.isfinite(latitude).all()
        or not np.isfinite(longitude).all()
        or np.any((latitude < -90.0) | (latitude > 90.0))
    ):
        raise ValueError("Flight coordinates must be finite valid latitude/longitude.")

    longitude = (longitude + 180.0) % 360.0 - 180.0
    if longitude.max() - longitude.min() > 180.0:
        west, east = -180.0, 180.0
    else:
        west = math.floor(float(longitude.min()) - buffer_degrees)
        east = math.ceil(float(longitude.max()) + buffer_degrees)
        if west < -180.0 or east > 180.0:
            west, east = -180.0, 180.0

    north = min(90.0, math.ceil(float(latitude.max()) + buffer_degrees))
    south = max(-90.0, math.floor(float(latitude.min()) - buffer_degrees))
    return float(north), float(west), float(south), float(east)


def build_era5_requests(
    flight_data: pd.DataFrame,
    requested_times: pd.DatetimeIndex,
    *,
    buffer_degrees: float = DEFAULT_AREA_BUFFER_DEGREES,
) -> tuple[
    tuple[float, float, float, float],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Plan pressure and forecast-radiation requests without network access."""
    times = _utc_naive_times(requested_times)
    area = cds_area_for_flight(flight_data, buffer_degrees)

    pressure_days: dict[pd.Timestamp, set[str]] = defaultdict(set)
    for timestamp in times:
        pressure_days[timestamp.normalize()].add(timestamp.strftime("%H:00"))
    pressure_groups: dict[
        tuple[int, int, tuple[str, ...]], list[str]
    ] = defaultdict(list)
    for day, hours in pressure_days.items():
        pressure_groups[
            (day.year, day.month, tuple(sorted(hours)))
        ].append(f"{day.day:02d}")

    pressure_requests = []
    ordered_pressure_groups = sorted(
        pressure_groups.items(),
        key=lambda item: (item[0][0], item[0][1], min(item[1])),
    )
    for (year, month, hours), month_days in ordered_pressure_groups:
        pressure_requests.append(
            {
                "product_type": ["reanalysis"],
                "variable": list(PRESSURE_VARIABLES),
                "year": [f"{year:04d}"],
                "month": [f"{month:02d}"],
                "day": sorted(month_days),
                "time": list(hours),
                "pressure_level": list(PRESSURE_LEVELS),
                "area": list(area),
                "data_format": "grib",
            }
        )

    radiation_days: dict[pd.Timestamp, set[str]] = defaultdict(set)
    for timestamp in times:
        radiation_days[timestamp.normalize()].add(timestamp.strftime("%H:00"))
    radiation_groups: dict[
        tuple[int, int, tuple[str, ...]], list[str]
    ] = defaultdict(list)
    for day, hours in radiation_days.items():
        radiation_groups[
            (day.year, day.month, tuple(sorted(hours)))
        ].append(f"{day.day:02d}")

    radiation_requests = []
    ordered_radiation_groups = sorted(
        radiation_groups.items(),
        key=lambda item: (item[0][0], item[0][1], min(item[1])),
    )
    for (year, month, hours), month_days in ordered_radiation_groups:
        radiation_requests.append(
            {
                "product_type": ["reanalysis"],
                "variable": list(RADIATION_VARIABLES),
                "year": [f"{year:04d}"],
                "month": [f"{month:02d}"],
                "day": sorted(month_days),
                "time": list(hours),
                "area": list(area),
                "data_format": "grib",
            }
        )

    return area, pressure_requests, radiation_requests


def _cache_path(
    cache_dir: Path,
    dataset: str,
    request: dict[str, object],
) -> Path:
    request_bytes = json.dumps(
        {"dataset": dataset, "request": request},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(request_bytes).hexdigest()[:20]
    kind = "pressure" if dataset == PRESSURE_DATASET else "radiation"
    return cache_dir / f"era5_{kind}_{digest}.grib"


def _new_cds_client() -> CDSRetriever:
    api_url = os.environ.get("CDSAPI_URL")
    api_key = os.environ.get("CDSAPI_KEY")
    if bool(api_url) != bool(api_key):
        raise ValueError(
            "Both CDSAPI_URL and CDSAPI_KEY must be configured together."
        )
    if not api_url and not (Path.home() / ".cdsapirc").is_file():
        raise ValueError(
            "Automatic ERA5 retrieval needs a CDS API configuration in "
            f"{Path.home() / '.cdsapirc'}. Configure it locally; do not put "
            "the access token in the project."
        )
    try:
        import cdsapi
    except ImportError as exc:
        raise RuntimeError(
            "The cdsapi package is required for automatic ERA5 retrieval."
        ) from exc
    if api_url and api_key:
        return cdsapi.Client(url=api_url, key=api_key)
    return cdsapi.Client()


def _retrieve_cached(
    dataset: str,
    request: dict[str, object],
    cache_dir: Path,
    client: CDSRetriever | None,
) -> tuple[Path, CDSRetriever | None]:
    target = _cache_path(cache_dir, dataset, request)
    if target.is_file() and target.stat().st_size > 0:
        return target, client

    if client is None:
        client = _new_cds_client()

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".era5-download-",
        suffix=".grib",
        dir=cache_dir,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        client.retrieve(dataset, request, str(temporary_path))
        if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
            raise OSError(f"CDS returned an empty ERA5 file for {dataset}.")
        temporary_path.replace(target)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return target, client


def download_era5_for_flight(
    flight_data: pd.DataFrame,
    requested_times: pd.DatetimeIndex,
    cache_dir: Path | None = None,
    *,
    client: CDSRetriever | None = None,
    buffer_degrees: float = DEFAULT_AREA_BUFFER_DEGREES,
    download_pressure: bool = True,
    download_radiation: bool = True,
) -> Era5Downloads:
    """Download missing ERA5 files and return the cached files for a flight."""
    if not download_pressure and not download_radiation:
        raise ValueError("At least one ERA5 dataset must be requested.")
    area, pressure_requests, radiation_requests = build_era5_requests(
        flight_data,
        requested_times,
        buffer_degrees=buffer_degrees,
    )
    cache_dir = Path(cache_dir or default_weather_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)

    pressure_files = []
    if download_pressure:
        for request in pressure_requests:
            path, client = _retrieve_cached(
                PRESSURE_DATASET,
                request,
                cache_dir,
                client,
            )
            pressure_files.append(path)

    radiation_files = []
    if download_radiation:
        for request in radiation_requests:
            path, client = _retrieve_cached(
                RADIATION_DATASET,
                request,
                cache_dir,
                client,
            )
            radiation_files.append(path)

    return Era5Downloads(
        pressure_files=tuple(pressure_files),
        radiation_files=tuple(radiation_files),
        area=area,
    )

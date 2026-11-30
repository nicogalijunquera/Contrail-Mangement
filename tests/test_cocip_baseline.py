import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

from run_cocip import (
    _open_grib_sources,
    _weather_quality_notes,
    load_reference_flight,
    load_scenario_flights,
    main as run_cocip_main,
    prepare_pressure_dataset,
    prepare_radiation_dataset,
    requested_times_for_flight,
)
from trajectory_scenarios import ALTITUDE_SCENARIOS


class TestWeatherQualityNotes(unittest.TestCase):
    def test_warns_when_pressure_grid_has_levels_above_20000_m(self):
        pressure = xr.Dataset(
            coords={"isobaricInhPa": [250.0, 50.0]},
        )

        notes = _weather_quality_notes(pressure)

        self.assertTrue(any("WARNING" in note and "54.75 hPa" in note for note in notes))
        self.assertTrue(any("manually supplied file provenance" in note for note in notes))

    def test_does_not_warn_for_pressure_levels_within_supported_range(self):
        pressure = xr.Dataset(
            coords={"isobaricInhPa": [250.0, 100.0]},
        )

        notes = _weather_quality_notes(pressure)

        self.assertFalse(any("WARNING" in note for note in notes))


class TestStrictWeatherPolicy(unittest.TestCase):
    def test_rejects_interpolated_pressure_in_strict_mode(self):
        with patch(
            "sys.argv",
            ["run_cocip.py", "--interpolated-pressure", "interpolated.nc"],
        ):
            with self.assertRaises(SystemExit) as error:
                run_cocip_main()

        self.assertEqual(error.exception.code, 2)


class TestOpenGribSources(unittest.TestCase):
    def test_combines_files_in_time_order(self):
        later = xr.Dataset(
            {"field": (("time",), [2.0])},
            coords={"time": np.array(["2019-01-02"], dtype="datetime64[ns]")},
        )
        earlier = xr.Dataset(
            {"field": (("time",), [1.0])},
            coords={"time": np.array(["2019-01-01"], dtype="datetime64[ns]")},
        )
        opened_datasets = []

        with patch(
            "run_cocip.cfgrib.open_datasets",
            side_effect=[[later], [earlier]],
        ):
            result = _open_grib_sources(
                [Path("later.grib"), Path("earlier.grib")],
                {"field"},
                opened_datasets,
            )

        self.assertEqual(
            list(pd.DatetimeIndex(result.time.values)),
            [pd.Timestamp("2019-01-01"), pd.Timestamp("2019-01-02")],
        )
        self.assertEqual(len(opened_datasets), 2)
        self.assertIs(opened_datasets[0], later)
        self.assertIs(opened_datasets[1], earlier)


class TestRequestedTimesForFlight(unittest.TestCase):
    def test_covers_flight_and_maximum_contrail_age_on_hourly_boundaries(self):
        flight = pd.DataFrame(
            {
                "time": [
                    "2019-01-05T01:19:45Z",
                    "2019-01-05T04:00:21Z",
                ]
            }
        )

        result = requested_times_for_flight(flight, max_age_hours=10)

        self.assertEqual(result[0], pd.Timestamp("2019-01-05 01:00:00"))
        self.assertEqual(result[-1], pd.Timestamp("2019-01-05 15:00:00"))
        self.assertEqual(len(result), 15)

    def test_rejects_missing_or_invalid_times(self):
        with self.assertRaisesRegex(ValueError, "missing the 'time' column"):
            requested_times_for_flight(pd.DataFrame({"altitude": [10000]}))
        with self.assertRaises(ValueError):
            requested_times_for_flight(
                pd.DataFrame({"time": ["not a timestamp"]})
            )


class TestPreparePressureDataset(unittest.TestCase):
    def setUp(self):
        variables = ("t", "q", "u", "v", "w", "ciwc")
        dims = ("time", "isobaricInhPa", "latitude", "longitude")
        coords = {
            "time": np.array(
                [
                    "2019-01-05T00:00",
                    "2019-01-05T01:00",
                    "2019-01-05T02:00",
                ],
                dtype="datetime64[ns]",
            ),
            "isobaricInhPa": [250],
            "latitude": [55.0],
            "longitude": [-10.0],
        }
        self.pressure = xr.Dataset(
            {
                name: (dims, np.full((3, 1, 1, 1), value, dtype=np.float32))
                for name, value in zip(variables, range(2, 8))
            },
            coords=coords,
        )
        self.requested = pd.date_range(
            "2019-01-05 00:00", "2019-01-05 02:00", freq="h"
        )

    def test_accepts_complete_pressure_hours_without_interpolation(self):
        result = prepare_pressure_dataset(self.pressure, self.requested)

        self.assertTrue(pd.DatetimeIndex(result.time.values).equals(self.requested))
        self.assertEqual(result.sizes["level"], 1)

    def test_rejects_missing_requested_pressure_hour(self):
        missing_hour = self.pressure.drop_sel(
            time=np.datetime64("2019-01-05T01:00")
        )
        with self.assertRaisesRegex(ValueError, "cover every requested hour"):
            prepare_pressure_dataset(missing_hour, requested_times=self.requested)


class TestPrepareRadiationDataset(unittest.TestCase):
    def setUp(self):
        self.valid_time = np.array(
            [
                ["2019-01-05T01:00", "2019-01-05T02:00"],
                ["2019-01-05T02:00", "2019-01-05T03:00"],
            ],
            dtype="datetime64[ns]",
        )
        solar = np.full((2, 2, 1, 1), np.nan, dtype=np.float32)
        thermal = np.full_like(solar, np.nan)
        solar[0, 0] = 10.0
        solar[1, 0] = 20.0
        solar[1, 1] = 30.0
        thermal[0, 0] = -100.0
        thermal[1, 0] = -200.0
        thermal[1, 1] = -300.0
        self.source = xr.Dataset(
            {
                "tsr": (
                    ("time", "step", "latitude", "longitude"),
                    solar,
                    {"units": "J m**-2"},
                ),
                "ttr": (
                    ("time", "step", "latitude", "longitude"),
                    thermal,
                    {"units": "J m**-2"},
                ),
            },
            coords={
                "time": np.array(
                    ["2019-01-04T18:00", "2019-01-05T00:00"],
                    dtype="datetime64[ns]",
                ),
                "step": [np.timedelta64(1, "h"), np.timedelta64(2, "h")],
                "latitude": [55.0],
                "longitude": [-10.0],
                "valid_time": (("time", "step"), self.valid_time),
            },
        )

    def test_selects_complete_grids_using_valid_time(self):
        requested = pd.date_range("2019-01-05 01:00", "2019-01-05 03:00", freq="h")

        result = prepare_radiation_dataset(self.source, requested)

        self.assertEqual(list(result.data_vars), [
            "top_net_solar_radiation",
            "top_net_thermal_radiation",
        ])
        self.assertEqual(result.sizes, {
            "longitude": 1,
            "latitude": 1,
            "level": 1,
            "time": 3,
        })
        np.testing.assert_array_equal(
            result["top_net_solar_radiation"].values[0, 0, 0, :],
            [10.0, 20.0, 30.0],
        )
        np.testing.assert_array_equal(
            result["top_net_thermal_radiation"].values[0, 0, 0, :],
            [-100.0, -200.0, -300.0],
        )
        self.assertEqual(result["top_net_solar_radiation"].attrs["units"], "J m**-2")

    def test_rejects_missing_valid_hour(self):
        requested = pd.date_range("2019-01-05 01:00", "2019-01-05 04:00", freq="h")

        with self.assertRaisesRegex(ValueError, "complete tsr grid"):
            prepare_radiation_dataset(self.source, requested)

    def test_rejects_unexpected_radiation_units(self):
        self.source["tsr"].attrs["units"] = "W m**-2"

        with self.assertRaisesRegex(ValueError, "Expected tsr units"):
            prepare_radiation_dataset(
                self.source,
                pd.date_range("2019-01-05 01:00", periods=1, freq="h"),
            )

    def test_converts_integer_emissions_index_to_float(self):
        flight_data = pd.DataFrame(
            {
                "time": ["2019-01-05 01:00:00+00:00"],
                "longitude": [-10.0],
                "latitude": [55.0],
                "altitude": [10972.8],
                "true_airspeed": [230.0],
                "mach_number": [0.79],
                "aircraft_mass": [236000.0],
                "fuel_flow": [1.6],
                "engine_efficiency": [0.4],
                "nvpm_ei_n": [1500000000000000],
                "flight_id": ["reference"],
                "aircraft_type": ["A359"],
                "wingspan": [64.75],
            }
        )
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "flight.csv"
            flight_data.to_csv(path, index=False)

            flight = load_reference_flight(path)

        self.assertEqual(flight.data["nvpm_ei_n"].dtype, np.dtype("float64"))

    def test_loads_all_altitude_scenarios_with_expected_offsets(self):
        flight_rows = []
        for scenario, offset_ft in ALTITUDE_SCENARIOS:
            flight_rows.append(
                {
                    "time": "2019-01-05 01:00:00+00:00",
                    "longitude": -10.0,
                    "latitude": 55.0,
                    "altitude": 10972.8 + offset_ft * 0.3048,
                    "true_airspeed": 230.0,
                    "mach_number": 0.79,
                    "aircraft_mass": 236000.0,
                    "fuel_flow": 1.6,
                    "engine_efficiency": 0.4,
                    "nvpm_ei_n": 1500000000000000,
                    "flight_id": f"reference__{scenario}",
                    "source_flight_id": "reference",
                    "aircraft_type": "A359",
                    "wingspan": 64.75,
                    "scenario": scenario,
                    "altitude_offset_ft": offset_ft,
                }
            )
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scenarios.csv"
            pd.DataFrame(flight_rows).to_csv(path, index=False)

            loaded = load_scenario_flights(path)

        self.assertEqual(
            [(name, offset) for name, offset, _ in loaded],
            list(ALTITUDE_SCENARIOS),
        )
        self.assertTrue(all(len(flight) == 1 for _, _, flight in loaded))

    def test_rejects_scenario_with_incorrect_offset(self):
        flight_rows = []
        for scenario, offset_ft in ALTITUDE_SCENARIOS:
            flight_rows.append(
                {
                    "time": "2019-01-05 01:00:00+00:00",
                    "longitude": -10.0,
                    "latitude": 55.0,
                    "altitude": 10972.8,
                    "true_airspeed": 230.0,
                    "mach_number": 0.79,
                    "aircraft_mass": 236000.0,
                    "fuel_flow": 1.6,
                    "engine_efficiency": 0.4,
                    "nvpm_ei_n": 1500000000000000,
                    "flight_id": f"reference__{scenario}",
                    "source_flight_id": "reference",
                    "aircraft_type": "A359",
                    "wingspan": 64.75,
                    "scenario": scenario,
                    "altitude_offset_ft": offset_ft,
                }
            )
        flight_rows[1]["altitude_offset_ft"] = 900
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "scenarios.csv"
            pd.DataFrame(flight_rows).to_csv(path, index=False)

            with self.assertRaisesRegex(ValueError, "must use offset 1000 ft"):
                load_scenario_flights(path)


if __name__ == "__main__":
    unittest.main()

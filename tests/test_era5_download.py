import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from era5_download import (
    PRESSURE_DATASET,
    RADIATION_DATASET,
    _new_cds_client,
    build_era5_requests,
    cds_area_for_flight,
    download_era5_for_flight,
)


class FakeCDSClient:
    def __init__(self):
        self.requests = []

    def retrieve(self, name, request, target):
        self.requests.append((name, request))
        Path(target).write_bytes(b"GRIB test content")


class TestEra5RequestPlanning(unittest.TestCase):
    def setUp(self):
        self.flight = pd.DataFrame(
            {
                "latitude": [43.25, 49.01],
                "longitude": [2.06, 4.85],
            }
        )

    def test_builds_buffered_cds_area(self):
        self.assertEqual(
            cds_area_for_flight(self.flight),
            (65.0, -13.0, 28.0, 20.0),
        )

    def test_requests_pressure_and_radiation_valid_times_by_day(self):
        requested = pd.date_range(
            "2017-12-01 12:00",
            "2017-12-02 03:00",
            freq="h",
        )

        area, pressure, radiation = build_era5_requests(
            self.flight,
            requested,
        )

        self.assertEqual(area, (65.0, -13.0, 28.0, 20.0))
        self.assertEqual(len(pressure), 2)
        self.assertEqual(
            [(item["day"], item["time"]) for item in pressure],
            [
                (["01"], [f"{hour:02d}:00" for hour in range(12, 24)]),
                (["02"], ["00:00", "01:00", "02:00", "03:00"]),
            ],
        )
        self.assertEqual(len(radiation), 2)
        self.assertEqual(
            [(item["day"], item["time"]) for item in radiation],
            [
                (["01"], [f"{hour:02d}:00" for hour in range(12, 24)]),
                (["02"], ["00:00", "01:00", "02:00", "03:00"]),
            ],
        )

    def test_requests_radiation_for_the_a350_valid_time_window(self):
        requested = pd.date_range(
            "2019-01-05 01:00",
            "2019-01-05 15:00",
            freq="h",
        )

        _, _, radiation = build_era5_requests(self.flight, requested)

        self.assertEqual(len(radiation), 1)
        self.assertEqual(
            (
                radiation[0]["year"],
                radiation[0]["month"],
                radiation[0]["day"],
                radiation[0]["time"],
            ),
            (
                ["2019"],
                ["01"],
                ["05"],
                [f"{hour:02d}:00" for hour in range(1, 16)],
            ),
        )

    def test_splits_pressure_requests_at_month_boundaries(self):
        requested = pd.date_range(
            "2017-12-31 22:00",
            "2018-01-01 02:00",
            freq="h",
        )

        _, pressure, radiation = build_era5_requests(self.flight, requested)

        self.assertEqual(len(pressure), 2)
        self.assertEqual(
            [
                (item["year"], item["month"], item["day"], item["time"])
                for item in pressure
            ],
            [
                (["2017"], ["12"], ["31"], ["22:00", "23:00"]),
                (["2018"], ["01"], ["01"], ["00:00", "01:00", "02:00"]),
            ],
        )
        self.assertEqual(
            [
                (item["year"], item["month"], item["day"], item["time"])
                for item in radiation
            ],
            [
                (["2017"], ["12"], ["31"], ["22:00", "23:00"]),
                (["2018"], ["01"], ["01"], ["00:00", "01:00", "02:00"]),
            ],
        )

    def test_wraps_longitude_area_for_dateline_routes(self):
        flight = pd.DataFrame(
            {
                "latitude": [10.0, 11.0],
                "longitude": [179.0, -179.0],
            }
        )

        self.assertEqual(
            cds_area_for_flight(flight, buffer_degrees=2.0),
            (13.0, -180.0, 8.0, 180.0),
        )


class TestCDSClientConfiguration(unittest.TestCase):
    def test_builds_client_from_explicit_environment_credentials(self):
        environment = {
            "CDSAPI_URL": "https://cds.example.test/api",
            "CDSAPI_KEY": "test-key",
        }
        with patch.dict(os.environ, environment, clear=True):
            with patch("cdsapi.Client") as constructor:
                client = _new_cds_client()

        self.assertIs(client, constructor.return_value)
        constructor.assert_called_once_with(
            url="https://cds.example.test/api",
            key="test-key",
        )

    def test_rejects_incomplete_environment_credentials(self):
        with patch.dict(
            os.environ,
            {"CDSAPI_URL": "https://cds.example.test/api"},
            clear=True,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Both CDSAPI_URL and CDSAPI_KEY",
            ):
                _new_cds_client()


class TestEra5DownloadCache(unittest.TestCase):
    def test_downloads_only_radiation_when_pressure_is_supplied_locally(self):
        flight = pd.DataFrame(
            {
                "latitude": [43.25, 49.01],
                "longitude": [2.06, 4.85],
            }
        )
        requested = pd.date_range(
            "2017-12-01 12:00",
            "2017-12-01 14:00",
            freq="h",
        )

        with TemporaryDirectory() as temp_dir:
            client = FakeCDSClient()
            downloads = download_era5_for_flight(
                flight,
                requested,
                Path(temp_dir),
                client=client,
                download_pressure=False,
            )

        self.assertEqual(downloads.pressure_files, ())
        self.assertEqual(len(downloads.radiation_files), 1)
        self.assertEqual(
            [name for name, _ in client.requests],
            [RADIATION_DATASET],
        )

    def test_downloads_once_and_reuses_cached_files(self):
        flight = pd.DataFrame(
            {
                "latitude": [43.25, 49.01],
                "longitude": [2.06, 4.85],
            }
        )
        requested = pd.date_range(
            "2017-12-01 12:00",
            "2017-12-01 14:00",
            freq="h",
        )

        with TemporaryDirectory() as temp_dir:
            client = FakeCDSClient()
            first = download_era5_for_flight(
                flight,
                requested,
                Path(temp_dir),
                client=client,
            )
            second = download_era5_for_flight(
                flight,
                requested,
                Path(temp_dir),
                client=client,
            )

            self.assertEqual(len(client.requests), 2)
            self.assertEqual(
                [name for name, _ in client.requests],
                [PRESSURE_DATASET, RADIATION_DATASET],
            )
            self.assertEqual(first, second)
            self.assertTrue(all(path.is_file() for path in first.pressure_files))
            self.assertTrue(all(path.is_file() for path in first.radiation_files))


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from process_flight import process_flight_csv


class TestProcessFlightEngineInput(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame(
            {
                "Longitude (degrees)": [-10.0, -10.2],
                "Latitude (degrees)": [55.0, 55.1],
                "Altitude (feet)": [36000, 36000],
                "UTC time": [1546651185, 1546651245],
                "True airspeed (m s-1)": [230.0, 230.0],
                "Mach Number": [0.79, 0.79],
                "Aircraft mass (kg)": [236000.0, 235000.0],
                "Fuel mass flow rate (kg s-1)": [1.6, 1.6],
                "Overall propulsion efficiency": [0.4, 0.4],
                "nvPM number emissions index (kg-1)": [1.5e15, 1.5e15],
                "ICAO Aircraft Type": ["A359", "A359"],
                "Wingspan (m)": [64.75, 64.75],
            }
        )

    def test_marks_fuel_estimate_unavailable_when_engine_is_missing(self):
        with TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "flight.csv"
            self.raw.to_csv(input_path, index=False)
            clean_path, summary_path, *_ = process_flight_csv(
                input_path,
                Path(temp_dir),
                run_name="flight",
            )

            cleaned = pd.read_csv(clean_path)
            summary = summary_path.read_text(encoding="utf-8")

        self.assertNotIn("engine_type", cleaned.columns)
        self.assertIn("Engine type: not supplied", summary)
        self.assertIn("OpenAP fuel estimation is unavailable", summary)

    def test_preserves_complete_explicit_engine_type(self):
        self.raw["engine_type"] = ["TRENT XWB-84", "TRENT XWB-84"]

        with TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "flight.csv"
            self.raw.to_csv(input_path, index=False)
            clean_path, summary_path, *_ = process_flight_csv(
                input_path,
                Path(temp_dir),
                run_name="flight",
            )

            cleaned = pd.read_csv(clean_path)
            summary = summary_path.read_text(encoding="utf-8")

        self.assertEqual(
            cleaned["engine_type"].tolist(),
            ["TRENT XWB-84", "TRENT XWB-84"],
        )
        self.assertIn("Engine type supplied: TRENT XWB-84", summary)


if __name__ == "__main__":
    unittest.main()

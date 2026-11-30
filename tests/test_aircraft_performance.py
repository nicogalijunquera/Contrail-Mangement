import unittest

import numpy as np
import pandas as pd

from aircraft_performance import (
    available_aircraft_types,
    estimate_flight_fuel,
    estimate_scenario_fuel,
)


class TestAircraftPerformance(unittest.TestCase):
    def setUp(self):
        times = pd.date_range("2019-01-05 01:00:00", periods=3, freq="min", tz="UTC")
        self.flight = pd.DataFrame(
            {
                "time": times,
                "longitude": [-10.0, -10.2, -10.4],
                "latitude": [55.0, 55.1, 55.2],
                "altitude": [10972.8, 10972.8, 10972.8],
                "true_airspeed": [230.0, 230.0, 230.0],
                "aircraft_mass": [236000.0, 235000.0, 234000.0],
                "aircraft_type": ["A359"] * 3,
                "engine_type": ["TRENT XWB-84"] * 3,
                "air_temperature": [216.65] * 3,
                "fuel_flow": [1.6] * 3,
                "flight_id": ["reference__baseline"] * 3,
                "source_flight_id": ["reference"] * 3,
                "scenario": ["baseline"] * 3,
                "altitude_offset_ft": [0] * 3,
            }
        )

    def test_lists_native_a350_profile(self):
        self.assertIn("A359", available_aircraft_types())

    def test_estimates_fuel_and_updates_mass_over_time(self):
        estimated = estimate_flight_fuel(self.flight)

        self.assertEqual(len(estimated), 3)
        self.assertTrue((estimated["openap_fuel_flow_kg_s"] > 0).all())
        self.assertTrue(
            np.all(np.diff(estimated["openap_aircraft_mass_kg"].to_numpy()) < 0)
        )
        self.assertEqual(
            estimated["openap_fuel_curve"].iloc[0],
            "generic fuel curve scaled by engine data",
        )
        self.assertIn(
            "generic fuel curve",
            estimated["research_quality_notes"].iloc[0],
        )
        self.assertIn(
            "provenance is not established",
            estimated["research_quality_notes"].iloc[0],
        )
        self.assertNotEqual(estimated["openap_version"].iloc[0], "unknown")
        self.assertGreater(
            estimated["openap_interval_fuel_burn_kg"].sum(),
            0.0,
        )

    def test_warns_when_air_temperature_is_missing(self):
        flight = self.flight.drop(columns="air_temperature")

        estimated = estimate_flight_fuel(flight)

        self.assertIn(
            "International Standard Atmosphere temperature",
            estimated["research_quality_notes"].iloc[0],
        )

    def test_summarizes_scenarios_against_same_flight_baseline(self):
        baseline = self.flight.copy()
        higher = self.flight.copy()
        baseline["flight_id"] = "reference__baseline"
        higher["flight_id"] = "reference__altitude_up_1000_ft"
        higher["scenario"] = "altitude_up_1000_ft"
        higher["altitude_offset_ft"] = 1000
        higher["altitude"] = 11277.6
        data = pd.concat([baseline, higher], ignore_index=True)

        waypoints, summary = estimate_scenario_fuel(data)

        self.assertEqual(len(waypoints), 6)
        self.assertEqual(len(summary), 2)
        self.assertTrue(np.isfinite(summary["estimated_fuel_burn_kg"]).all())
        self.assertEqual(
            summary.loc[summary["scenario"] == "baseline", "additional_fuel_vs_baseline_kg"].iloc[0],
            0.0,
        )
        self.assertTrue(
            np.isfinite(summary["co2_change_vs_baseline_kg"]).all()
        )
        candidate_notes = summary.loc[
            summary["scenario"] == "altitude_up_1000_ft",
            "research_quality_notes",
        ].iloc[0]
        self.assertIn("climb/descent transition fuel", candidate_notes)

    def test_rejects_non_native_aircraft_type(self):
        data = self.flight.copy()
        data["aircraft_type"] = "NOT_AN_AIRCRAFT"

        with self.assertRaisesRegex(ValueError, "no native aircraft profile"):
            estimate_flight_fuel(data)

    def test_rejects_missing_engine_instead_of_using_openap_default(self):
        data = self.flight.drop(columns="engine_type")

        with self.assertRaisesRegex(
            ValueError,
            "explicit engine_type is required.*default engine will not be assumed",
        ):
            estimate_flight_fuel(data)

    def test_rejects_engine_without_openap_profile(self):
        data = self.flight.copy()
        data["engine_type"] = "NOT_AN_ENGINE"

        with self.assertRaisesRegex(ValueError, "no engine profile"):
            estimate_flight_fuel(data)


if __name__ == "__main__":
    unittest.main()

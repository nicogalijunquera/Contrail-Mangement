import unittest

import pandas as pd

from trajectory_scenarios import ALTITUDE_SCENARIOS, create_altitude_scenarios


class TestCreateAltitudeScenarios(unittest.TestCase):
    def setUp(self):
        self.flight = pd.DataFrame(
            {
                "flight_id": ["reference", "reference"],
                "altitude": [10972.8, 10972.8],
                "fuel_flow": [1.5, 1.6],
                "longitude": [-10.0, -10.2],
            }
        )

    def test_creates_baseline_and_four_altitude_offsets(self):
        result = create_altitude_scenarios(self.flight)

        self.assertEqual(len(result), len(self.flight) * len(ALTITUDE_SCENARIOS))
        self.assertEqual(set(result["scenario"]), {name for name, _ in ALTITUDE_SCENARIOS})
        for scenario, offset_ft in ALTITUDE_SCENARIOS:
            scenario_rows = result[result["scenario"] == scenario]
            expected_altitude = 10972.8 + offset_ft * 0.3048
            self.assertTrue(
                (scenario_rows["altitude"] - expected_altitude).abs().lt(1e-9).all()
            )
            self.assertEqual(
                scenario_rows["altitude_offset_ft"].unique().tolist(), [offset_ft]
            )

    def test_accepts_user_selected_offsets(self):
        result = create_altitude_scenarios(self.flight, (500, -1500))

        self.assertEqual(
            result["scenario"].drop_duplicates().tolist(),
            ["baseline", "altitude_up_500_ft", "altitude_down_1500_ft"],
        )

    def test_preserves_measured_values_and_labels_scenario_flight_ids(self):
        result = create_altitude_scenarios(self.flight)
        offset_scenario = result[result["scenario"] == "altitude_up_1000_ft"]

        self.assertEqual(offset_scenario["fuel_flow"].tolist(), [1.5, 1.6])
        self.assertEqual(offset_scenario["longitude"].tolist(), [-10.0, -10.2])
        self.assertEqual(
            offset_scenario["source_flight_id"].tolist(), ["reference", "reference"]
        )
        self.assertEqual(
            offset_scenario["flight_id"].unique().tolist(),
            ["reference__altitude_up_1000_ft"],
        )

    def test_rejects_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            create_altitude_scenarios(pd.DataFrame({"altitude": [10000]}))

    def test_rejects_non_finite_altitude(self):
        flight = self.flight.copy()
        flight.loc[0, "altitude"] = float("nan")

        with self.assertRaisesRegex(ValueError, "finite"):
            create_altitude_scenarios(flight)


if __name__ == "__main__":
    unittest.main()

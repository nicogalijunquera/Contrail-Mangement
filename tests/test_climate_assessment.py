import unittest

import pandas as pd

from climate_assessment import assess_climate_scenarios


class TestClimateAssessment(unittest.TestCase):
    def setUp(self):
        self.cocip = pd.DataFrame({
            "scenario": ["baseline", "avoidance"],
            "total_ef_j": [1.0e12, 0.5e12],
        })
        self.fuel = pd.DataFrame({
            "scenario": ["baseline", "avoidance"],
            "estimated_fuel_burn_kg": [1000.0, 1010.0],
        })

    def test_reports_positive_net_penalty_with_horizon_and_uncertainty(self):
        result = assess_climate_scenarios(
            self.cocip, self.fuel, horizon_years=100
        ).set_index("scenario")
        row = result.loc["avoidance"]
        self.assertEqual(row["horizon_years"], 100)
        self.assertEqual(row["additional_fuel_kg"], 10.0)
        self.assertGreater(row["avoided_contrail_co2e_kg_central"], 0)
        self.assertLessEqual(row["net_co2e_change_kg_low"], row["net_co2e_change_kg_high"])

    def test_signed_cooling_case_is_not_flipped_into_avoided_benefit(self):
        cocip = pd.DataFrame({
            "scenario": ["baseline", "candidate"],
            "total_ef_j": [-1.0e12, 0.0],
        })
        fuel = pd.DataFrame({
            "scenario": ["baseline", "candidate"],
            "estimated_fuel_burn_kg": [1000.0, 1000.0],
        })
        result = assess_climate_scenarios(cocip, fuel).set_index("scenario")
        self.assertLess(result.loc["candidate", "avoided_contrail_co2e_kg_central"], 0)

    def test_zero_baseline_forcing_still_allows_absolute_climate_comparison(self):
        cocip = pd.DataFrame({
            "scenario": ["baseline", "candidate"],
            "total_ef_j": [0.0, 0.0],
        })
        fuel = pd.DataFrame({
            "scenario": ["baseline", "candidate"],
            "estimated_fuel_burn_kg": [1000.0, 1010.0],
        })

        result = assess_climate_scenarios(cocip, fuel).set_index("scenario")

        self.assertEqual(
            result.loc["candidate", "avoided_contrail_co2e_kg_central"], 0.0
        )
        self.assertGreater(result.loc["candidate", "net_co2e_change_kg_central"], 0.0)

    def test_requires_supported_horizon_and_matching_scenarios(self):
        with self.assertRaisesRegex(ValueError, "20 or 100"):
            assess_climate_scenarios(self.cocip, self.fuel, horizon_years=50)
        with self.assertRaisesRegex(ValueError, "matching scenarios"):
            assess_climate_scenarios(
                self.cocip,
                self.fuel.iloc[:1],
            )


if __name__ == "__main__":
    unittest.main()

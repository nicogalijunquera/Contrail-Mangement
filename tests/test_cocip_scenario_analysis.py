import unittest

import numpy as np
import pandas as pd

from analyze_cocip_scenarios import (
    HUMIDITY_SENSITIVITY_VALUES,
    summarize_humidity_sensitivity,
    summarize_scenarios,
)
from climate_assessment import assess_climate_scenarios
from trajectory_scenarios import ALTITUDE_SCENARIOS


class TestSummarizeScenarios(unittest.TestCase):
    def setUp(self):
        totals = {
            "baseline": 20.0,
            "altitude_up_1000_ft": 30.0,
            "altitude_down_1000_ft": 10.0,
            "altitude_up_2000_ft": 5.0,
            "altitude_down_2000_ft": 40.0,
        }
        rows = []
        for scenario, offset_ft in ALTITUDE_SCENARIOS:
            rows.extend(
                [
                    {
                        "scenario": scenario,
                        "altitude_offset_ft": offset_ft,
                        "ef": totals[scenario] / 2.0,
                    },
                    {
                        "scenario": scenario,
                        "altitude_offset_ft": offset_ft,
                        "ef": totals[scenario] / 2.0,
                    },
                ]
            )
        self.data = pd.DataFrame(rows)

    def test_sums_energy_forcing_and_compares_to_baseline(self):
        summary = summarize_scenarios(self.data)

        self.assertEqual(summary["scenario"].tolist(), list(dict(ALTITUDE_SCENARIOS)))
        self.assertEqual(summary["waypoint_count"].tolist(), [2] * 5)
        np.testing.assert_allclose(
            summary["total_ef_j"],
            [20.0, 30.0, 10.0, 5.0, 40.0],
        )
        np.testing.assert_allclose(
            summary["change_from_baseline_pct"],
            [0.0, 50.0, -50.0, -75.0, 100.0],
        )

    def test_rejects_missing_energy_forcing(self):
        data = self.data.copy()
        data.loc[0, "ef"] = np.nan

        with self.assertRaisesRegex(ValueError, "non-finite"):
            summarize_scenarios(data)

    def test_rejects_incorrect_scenario_offset(self):
        data = self.data.copy()
        data.loc[data["scenario"] == "altitude_up_1000_ft", "altitude_offset_ft"] = 900

        with self.assertRaisesRegex(ValueError, "must use offset 1000 ft"):
            summarize_scenarios(data)

    def test_keeps_absolute_comparison_when_baseline_forcing_is_zero(self):
        data = self.data.copy()
        data.loc[data["scenario"] == "baseline", "ef"] = 0.0

        summary = summarize_scenarios(data).set_index("scenario")

        self.assertTrue(summary["change_from_baseline_pct"].isna().all())
        self.assertEqual(summary.loc["baseline", "change_from_baseline_j"], 0.0)
        self.assertEqual(
            summary.loc["altitude_up_1000_ft", "change_from_baseline_j"], 30.0
        )

    def test_zero_baseline_summary_continues_into_climate_comparison(self):
        data = self.data.copy()
        data.loc[data["scenario"] == "baseline", "ef"] = 0.0
        cocip_summary = summarize_scenarios(data)
        fuel_summary = pd.DataFrame({
            "scenario": list(dict(ALTITUDE_SCENARIOS)),
            "estimated_fuel_burn_kg": [1000.0, 1001.0, 1002.0, 1003.0, 1004.0],
        })

        comparison = assess_climate_scenarios(cocip_summary, fuel_summary)

        self.assertEqual(len(comparison), 5)
        self.assertEqual(
            float(comparison.loc[comparison["scenario"] == "baseline", "net_co2e_change_kg_central"].iloc[0]),
            0.0,
        )

    def test_summarizes_scenarios_separately_for_each_humidity_setting(self):
        settings = []
        for rhi_adj in HUMIDITY_SENSITIVITY_VALUES:
            setting = self.data.copy()
            setting["rhi_adj"] = rhi_adj
            setting["ef"] *= rhi_adj / 0.97
            settings.append(setting)
        data = pd.concat(settings, ignore_index=True)

        summary = summarize_humidity_sensitivity(data)

        self.assertEqual(
            summary["rhi_adj"].drop_duplicates().tolist(),
            list(HUMIDITY_SENSITIVITY_VALUES),
        )
        self.assertEqual(len(summary), len(HUMIDITY_SENSITIVITY_VALUES) * 5)
        baseline = summary[summary["scenario"] == "baseline"]
        np.testing.assert_allclose(baseline["change_from_baseline_pct"], 0.0)

    def test_rejects_incomplete_humidity_sensitivity_settings(self):
        data = self.data.copy()
        data["rhi_adj"] = 0.98

        with self.assertRaisesRegex(ValueError, "Expected humidity adjustments"):
            summarize_humidity_sensitivity(data)


if __name__ == "__main__":
    unittest.main()

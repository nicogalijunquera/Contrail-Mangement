import unittest

import numpy as np

from fuel_analysis import estimate_combustion_co2_kg, integrate_fuel_burn_kg


class TestIntegrateFuelBurnKg(unittest.TestCase):
    def test_integrates_using_nonuniform_time_intervals(self):
        result = integrate_fuel_burn_kg([0, 2, 5], [1, 3, 4])
        self.assertAlmostEqual(result, 14.5)

    def test_rejects_mismatched_input_lengths(self):
        with self.assertRaises(ValueError):
            integrate_fuel_burn_kg([0, 1], [1])

    def test_rejects_non_increasing_timestamps(self):
        with self.assertRaises(ValueError):
            integrate_fuel_burn_kg([0, 1, 1], [1, 2, 3])

    def test_rejects_negative_fuel_flow(self):
        with self.assertRaises(ValueError):
            integrate_fuel_burn_kg([0, 1], [1, -1])

    def test_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            integrate_fuel_burn_kg([0, np.inf], [1, 2])

    def test_estimates_combustion_co2_with_default_factor(self):
        result = estimate_combustion_co2_kg(1000)
        self.assertAlmostEqual(result, 3149.67)

    def test_allows_an_explicit_co2_factor(self):
        result = estimate_combustion_co2_kg(10, factor_kg_co2_per_kg_fuel=2.5)
        self.assertAlmostEqual(result, 25)

    def test_rejects_negative_fuel_burn(self):
        with self.assertRaises(ValueError):
            estimate_combustion_co2_kg(-1)

    def test_rejects_non_positive_co2_factor(self):
        with self.assertRaises(ValueError):
            estimate_combustion_co2_kg(1, factor_kg_co2_per_kg_fuel=0)


if __name__ == "__main__":
    unittest.main()

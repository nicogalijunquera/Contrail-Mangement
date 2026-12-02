from datetime import datetime, timezone
import unittest
from unittest.mock import patch

from route_explorer import (
    GFS_PRESSURE_LEVELS_HPA,
    RouteExplorerError,
    _check_gfs_dependencies,
    build_route_scenarios,
)


class TestRouteScenarioBuilder(unittest.TestCase):
    def test_gfs_pressure_levels_are_supported_by_forecast_source(self):
        supported_levels = {300, 250, 200, 150}
        self.assertTrue(set(GFS_PRESSURE_LEVELS_HPA).issubset(supported_levels))

    def test_reports_all_missing_gfs_dependencies_together(self):
        def fake_find_spec(module):
            return None if module in {"s3fs", "netCDF4"} else object()

        with patch("route_explorer.importlib.util.find_spec", side_effect=fake_find_spec):
            with self.assertRaises(RouteExplorerError) as caught:
                _check_gfs_dependencies()

        self.assertIn("netCDF4, s3fs", str(caught.exception))
        self.assertIn("pycontrails[gfs]", str(caught.exception))

    def test_builds_labelled_great_circle_and_altitude_cases(self):
        scenarios, metrics = build_route_scenarios(
            "LHR",
            "JFK",
            datetime(2026, 12, 10, 12, tzinfo=timezone.utc),
            waypoint_count=12,
        )
        self.assertEqual(scenarios["scenario"].nunique(), 5)
        self.assertEqual(len(scenarios), 12 * 5)
        self.assertEqual(metrics["waypoint_count"], 12)
        self.assertGreater(metrics["great_circle_distance_km"], 5000)
        self.assertEqual(
            scenarios.loc[scenarios["scenario"] == "baseline", "altitude_offset_ft"].unique().tolist(),
            [0],
        )

    def test_rejects_same_airport_and_naive_departure_time(self):
        with self.assertRaisesRegex(ValueError, "must differ"):
            build_route_scenarios(
                "LHR", "LHR", datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
            )
        with self.assertRaisesRegex(ValueError, "UTC timezone"):
            build_route_scenarios("LHR", "JFK", datetime(2026, 12, 10, 12))


if __name__ == "__main__":
    unittest.main()

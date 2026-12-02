import unittest

import pandas as pd

from streamlit_app import (
    MAX_FLIGHT_DURATION_HOURS,
    MAX_UPLOAD_BYTES,
    MAX_WAYPOINTS,
    _analysis_availability,
    _globe_html,
    _scenario_summary_for_display,
    validate_uploaded_flight,
    validate_weather_area,
)


def flight_csv(times):
    rows = ["UTC time"]
    rows.extend(str(timestamp) for timestamp in times)
    return ("\n".join(rows) + "\n").encode("utf-8")


class TestUploadedFlightLimits(unittest.TestCase):
    def test_accepts_flight_at_duration_limit(self):
        content = flight_csv([0, MAX_FLIGHT_DURATION_HOURS * 3600])

        self.assertEqual(
            validate_uploaded_flight(content),
            float(MAX_FLIGHT_DURATION_HOURS),
        )

    def test_rejects_file_over_size_limit(self):
        with self.assertRaisesRegex(ValueError, "5 MB"):
            validate_uploaded_flight(b"x" * (MAX_UPLOAD_BYTES + 1))

    def test_rejects_waypoint_count_over_limit(self):
        with self.assertRaisesRegex(ValueError, "waypoint limit"):
            validate_uploaded_flight(flight_csv(range(MAX_WAYPOINTS + 1)))

    def test_rejects_flight_over_duration_limit(self):
        content = flight_csv([0, MAX_FLIGHT_DURATION_HOURS * 3600 + 1])

        with self.assertRaisesRegex(ValueError, "duration limit"):
            validate_uploaded_flight(content)

    def test_requires_at_least_two_waypoints(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            validate_uploaded_flight(flight_csv([0]))


class TestWeatherAreaLimits(unittest.TestCase):
    def test_accepts_area_for_reference_route(self):
        flight = pd.DataFrame(
            {
                "latitude": [55.0, 61.0],
                "longitude": [-50.0, -10.0],
            }
        )

        self.assertEqual(
            validate_weather_area(flight),
            (76.0, -65.0, 40.0, 5.0),
        )

    def test_rejects_overwide_buffered_route(self):
        flight = pd.DataFrame(
            {
                "latitude": [0.0, 1.0],
                "longitude": [0.0, 66.0],
            }
        )

        with self.assertRaisesRegex(ValueError, "wider"):
            validate_weather_area(flight)

    def test_rejects_overtall_buffered_route(self):
        flight = pd.DataFrame(
            {
                "latitude": [-5.0, 6.0],
                "longitude": [0.0, 1.0],
            }
        )

        with self.assertRaisesRegex(ValueError, "taller"):
            validate_weather_area(flight)


class TestScenarioSummaryDisplay(unittest.TestCase):
    def test_formats_altitude_offsets_and_comparison_columns(self):
        summary = pd.DataFrame(
            {
                "scenario": ["baseline", "altitude_up_1000_ft", "altitude_down_2000_ft"],
                "altitude_offset_ft": [0.0, 1000.0, -2000.0],
                "waypoint_count": [12, 12, 12],
                "total_ef_j": [100.0, 80.0, 120.0],
                "change_from_baseline_j": [0.0, -20.0, 20.0],
                "change_from_baseline_pct": [0.0, -20.0, 20.0],
            }
        )

        display = _scenario_summary_for_display(summary)

        self.assertEqual(
            display["Scenario"].tolist(),
            ["Baseline", "Up +1,000 ft", "Down -2,000 ft"],
        )
        self.assertEqual(
            display.columns.tolist(),
            [
                "Scenario",
                "Altitude offset (ft)",
                "Waypoints",
                "Total energy forcing (J)",
                "Change vs baseline (J)",
                "Change vs baseline (%)",
            ],
        )
        self.assertEqual(display["Total energy forcing (J)"].tolist(), [100, 80, 120])

    def test_marks_percentage_change_undefined_when_baseline_is_zero(self):
        summary = pd.DataFrame(
            {
                "scenario": ["baseline", "altitude_up_1000_ft"],
                "altitude_offset_ft": [0.0, 1000.0],
                "waypoint_count": [12, 12],
                "total_ef_j": [0.0, 10.0],
                "change_from_baseline_j": [0.0, 10.0],
                "change_from_baseline_pct": [float("nan"), float("nan")],
            }
        )

        display = _scenario_summary_for_display(summary)

        self.assertEqual(display["Change vs baseline (%)"].tolist(), ["n/a", "n/a"])
        self.assertEqual(display["Change vs baseline (J)"].tolist(), [0.0, 10.0])


class TestAnalysisAvailability(unittest.TestCase):
    def test_keeps_unavailable_capabilities_separate(self):
        availability = _analysis_availability(
            flight_validated=True,
            weather_validated=True,
            cocip_completed=True,
        )

        self.assertEqual(
            [item["status"] for item in availability],
            ["Validated", "Compatible", "Completed", "Not run", "Unavailable"],
        )
        fuel = next(
            item for item in availability
            if item["analysis"] == "Aircraft performance"
        )
        climate = next(
            item for item in availability
            if item["analysis"] == "Net climate comparison"
        )
        self.assertIn("explicit engine information", fuel["detail"])
        self.assertIn("shared climate metric and time horizon", climate["detail"])

    def test_reports_pending_model_stages_before_a_run(self):
        availability = _analysis_availability(
            flight_validated=False,
            weather_validated=False,
            cocip_completed=False,
        )

        self.assertEqual(
            [item["status"] for item in availability[:3]],
            ["Not validated", "Not checked", "Not run"],
        )


class TestInteractiveGlobe(unittest.TestCase):
    def test_globe_contains_route_and_real_weather_tooltip_fields(self):
        route = pd.DataFrame({
            "latitude": [55.0, 56.0],
            "longitude": [-20.0, -19.0],
        })
        weather = pd.DataFrame({
            "latitude": [55.0],
            "longitude": [-20.0],
            "time": ["2019-01-05T01:00:00Z"],
            "air_temperature": [218.0],
            "rhi": [1.05],
            "ef": [2.5e9],
        })
        globe = _globe_html(route, weather)
        self.assertIn("Globe()", globe)
        self.assertIn("pathsData", globe)
        self.assertIn("air_temperature", globe)
        self.assertIn("RHi: ", globe)
        self.assertIn("2019-01-05T01:00:00Z", globe)
        self.assertIn("<span>150</span>", globe)
        self.assertIn("<span>70</span>", globe)
        self.assertIn("rhiColor(p.rhi)", globe)
        self.assertIn("Reset globe view", globe)
        self.assertIn("controls.enableRotate=true", globe)


if __name__ == "__main__":
    unittest.main()

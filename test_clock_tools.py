import tempfile
import unittest
from pathlib import Path

import experiments
import plots


class ClockToolTests(unittest.TestCase):
    def test_round_trip_compares_the_clocks_at_reunion(self):
        result = experiments.run_experiment("round_trip_clock", {})
        self.assertEqual(result["status"], "pass", result["detail"])
        data = result["data"]
        self.assertAlmostEqual(data["earth_years"], 2.5)
        self.assertAlmostEqual(data["traveler_years"], 1.5)
        self.assertAlmostEqual(data["difference_years"], 1)
        self.assertIn("instantaneous", result["detail"])

    def test_round_trip_uses_the_selected_distance_and_speed(self):
        result = experiments.run_experiment("round_trip_clock", {"distance_ly": 3, "speed_fraction": 0.6})
        self.assertEqual(result["status"], "pass", result["detail"])
        data = result["data"]
        self.assertAlmostEqual(data["earth_years"], 10)
        self.assertAlmostEqual(data["traveler_years"], 8)
        self.assertAlmostEqual(data["difference_years"], 2)

    def test_orbit_reports_signed_components_against_the_static_surface(self):
        result = experiments.run_experiment("orbit_clock", {})
        self.assertEqual(result["status"], "pass", result["detail"])
        data = result["data"]
        self.assertAlmostEqual(data["gravitational_us"], 45.724, places=3)
        self.assertAlmostEqual(data["kinematic_us"], -7.211, places=3)
        self.assertAlmostEqual(data["net_us"], 38.514, places=3)
        self.assertAlmostEqual(data["net_us_per_day"], 38.514, places=3)
        self.assertIn("static", result["detail"])

    def test_low_orbit_loses_time_and_the_offset_scales_with_duration(self):
        result = experiments.run_experiment("orbit_clock", {"altitude_km": 400, "duration_days": 2})
        self.assertEqual(result["status"], "pass", result["detail"])
        data = result["data"]
        self.assertAlmostEqual(data["net_us_per_day"], -24.743, places=3)
        self.assertAlmostEqual(data["net_us"], 2 * data["net_us_per_day"])

    def test_tool_catalog_lists_ordered_tools_and_validatable_defaults(self):
        self.assertTrue(callable(getattr(experiments, "tool_catalog", None)), "Tool catalog is unavailable")
        catalog = experiments.tool_catalog()
        self.assertEqual([tool["id"] for tool in catalog], [
            "gravity_clock", "velocity_clock", "causality_check", "round_trip_clock", "orbit_clock",
            "target_clock_offset", "eccentric_orbit_clock",
            "wormhole_qei", "casimir_throat", "ctc_qubit", "no_signal_qubit", "nonlinear_qm", "born_rule",
            "wormhole_bit", "pctc_bit",
            "gott_strings", "kerr_ctc", "time_machine_horizon",
            "time_jump_energy", "relativistic_rocket", "light_sail", "black_hole_time", "warp_wall_qei",
        ])
        for tool in catalog:
            with self.subTest(tool=tool["id"]):
                self.assertTrue(tool["name"])
                self.assertTrue(tool["description"])
                for field in tool["fields"]:
                    self.assertEqual(set(field), {"key", "label", "unit", "min", "max", "step", "default"})
                    self.assertLessEqual(field["min"], field["default"])
                    self.assertLessEqual(field["default"], field["max"])
                    # 0 means "any": inputs spanning many orders of magnitude cannot use a fixed step.
                    self.assertGreaterEqual(field["step"], 0)
                self.assertEqual(
                    experiments.validate_experiment(tool["id"], {}),
                    {field["key"]: field["default"] for field in tool["fields"]},
                )

    def test_new_tools_reject_non_numeric_and_out_of_range_inputs(self):
        self.assertTrue(callable(getattr(experiments, "validate_experiment", None)), "Tool validator is unavailable")
        invalid = [
            ("round_trip_clock", {"speed_fraction": 0}),
            ("round_trip_clock", {"speed_fraction": 1}),
            ("round_trip_clock", {"distance_ly": -1}),
            ("round_trip_clock", {"distance_ly": True}),
            ("orbit_clock", {"altitude_km": float("inf")}),
            ("orbit_clock", {"altitude_km": "20200"}),
            ("orbit_clock", {"duration_days": -1}),
            ("orbit_clock", {"expression": "2+2"}),
        ]
        for name, args in invalid:
            with self.subTest(name=name, args=args):
                with self.assertRaises(ValueError):
                    experiments.validate_experiment(name, args)
                self.assertEqual(experiments.run_experiment(name, args)["status"], "fail")

    def test_round_trip_figure_compares_the_saved_elapsed_times(self):
        data = {"distance_ly": 1, "speed_fraction": 0.8,
                "earth_years": 2.5, "traveler_years": 1.5, "difference_years": 1}
        spec = plots.plot_spec("round_trip_clock", data)
        self.assertIsNotNone(spec, "Round-trip figure is unavailable")
        self.assertIn("2.5", spec["caption"])
        self.assertIn("1.5", spec["caption"])
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(plots.render_plot("round_trip_clock", data, Path(directory)).startswith(plots.PNG_HEADER))

    def test_orbit_figure_preserves_a_negative_saved_offset(self):
        data = {"altitude_km": 400, "duration_days": 1,
                "gravitational_us": 3.553, "kinematic_us": -28.296, "net_us": -24.743}
        spec = plots.plot_spec("orbit_clock", data)
        self.assertIsNotNone(spec, "Orbit figure is unavailable")
        self.assertIn("-24.743", spec["caption"])
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(plots.render_plot("orbit_clock", data, Path(directory)).startswith(plots.PNG_HEADER))


if __name__ == "__main__":
    unittest.main()

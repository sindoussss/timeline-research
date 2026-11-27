import tempfile
import unittest
from pathlib import Path

import experiments
import plots


class SciPyToolTests(unittest.TestCase):
    def run_check(self, name, args):
        result = experiments.run_experiment(name, args)
        self.assertEqual(result["status"], "pass", result["detail"])
        data = result["data"]
        self.assertEqual(data["numeric"]["engine"], "SciPy")
        self.assertTrue(data["numeric"]["version"])
        return data

    def test_speed_recovers_a_known_lag(self):
        data = self.run_check("target_clock_offset", {"duration_s": 20, "target_lag_s": 4})
        self.assertAlmostEqual(data["speed_fraction"], 0.6, places=12)
        self.assertAlmostEqual(data["speed_km_s"], 179_875.4748, places=6)
        self.assertAlmostEqual(data["lag_s"], 4.0, places=12)

    def test_speed_at_zero_lag_is_zero(self):
        data = self.run_check("target_clock_offset", {"target_lag_s": 0})
        self.assertEqual(data["speed_fraction"], 0)
        self.assertEqual(data["lag_s"], 0)

    def test_target_near_numerical_zero_retains_its_lag(self):
        data = self.run_check("target_clock_offset", {"duration_s": 1e12, "target_lag_s": 0.000001})
        self.assertAlmostEqual(data["speed_fraction"] * 1e9, 1.414213562373, places=10)
        self.assertAlmostEqual(data["lag_s"] * 1e6, 1.0, places=10)

    def test_unreachable_target_reports_the_largest_supported_lag(self):
        result = experiments.run_experiment("target_clock_offset", {"duration_s": 20, "target_lag_s": 20})
        self.assertEqual(result["status"], "fail")
        self.assertIn("maximum lag", result["detail"])
        self.assertIn("0.999999c", result["detail"])

    def test_circular_limit_matches_the_analytic_circular_clock(self):
        data = self.run_check("eccentric_orbit_clock", {"perigee_km": 20_200, "apogee_km": 20_200})
        self.assertAlmostEqual(data["period_s"], 43104.521619575055, places=6)
        self.assertAlmostEqual(data["net_us"], 19.214225624013416, places=8)
        self.assertAlmostEqual(data["net_us"], data["circular_net_us"], places=8)
        self.assertAlmostEqual(data["offset_samples_us"][32], data["net_us"] / 2, places=8)

    def test_eccentric_orbit_has_a_varying_clock_rate(self):
        data = self.run_check("eccentric_orbit_clock", {"perigee_km": 400, "apogee_km": 12_000})
        self.assertAlmostEqual(data["period_s"], 14027.02981431005, places=6)
        self.assertAlmostEqual(data["net_us"], 2.3415311876911806, places=7)
        samples = data["offset_samples_us"]
        self.assertEqual(len(samples), 65)
        self.assertEqual(samples[0], 0)
        self.assertEqual(samples[-1], data["net_us"])
        self.assertLess(min(samples), 0)
        self.assertGreater(max(samples), data["net_us"])

    def test_numeric_fields_reject_invalid_inputs(self):
        invalid = [
            ("target_clock_offset", {"duration_s": 0}),
            ("target_clock_offset", {"target_lag_s": -1}),
            ("target_clock_offset", {"target_lag_s": True}),
            ("target_clock_offset", {"target_lag_s": float("nan")}),
            ("eccentric_orbit_clock", {"perigee_km": 0}),
            ("eccentric_orbit_clock", {"perigee_km": 450, "apogee_km": 400}),
            ("eccentric_orbit_clock", {"apogee_km": "12000"}),
            ("eccentric_orbit_clock", {"orbits": 1000}),
        ]
        for name, args in invalid:
            with self.subTest(name=name, args=args):
                with self.assertRaisesRegex(ValueError, "Invalid|Unexpected|Apogee"):
                    experiments.validate_experiment(name, args)

    def test_saved_numeric_tools_render_figures(self):
        for name in ("target_clock_offset", "eccentric_orbit_clock"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                data = self.run_check(name, {})
                self.assertIsNotNone(plots.plot_spec(name, data))
                self.assertTrue(plots.render_plot(name, data, Path(directory)).startswith(plots.PNG_HEADER))

    def test_eccentric_figure_rejects_a_corrupt_trace(self):
        data = self.run_check("eccentric_orbit_clock", {})
        data["offset_samples_us"].append(0.0)
        self.assertIsNone(plots.plot_spec("eccentric_orbit_clock", data))


if __name__ == "__main__":
    unittest.main()

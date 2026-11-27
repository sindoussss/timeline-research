import unittest

from experiments import run_experiment


class SymbolicExperimentTests(unittest.TestCase):
    def test_gravity_verifies_zero_height_and_exact_sign_reversal(self):
        result = run_experiment("gravity_clock", {"height_m": -10, "duration_s": 86_400})
        self.assertEqual(result["status"], "pass", result["detail"])
        data = result["data"]
        self.assertEqual(data.get("symbolic", {}).get("engine"), "SymPy")
        self.assertTrue(data["benchmarks"]["symbolic_height_reversal"])
        self.assertAlmostEqual(data["delta_ps"], -94.3, places=1)

    def test_velocity_verifies_the_invariant_and_small_clock_lag(self):
        result = run_experiment("velocity_clock", {"speed_fraction": 1e-12, "duration_s": 20})
        self.assertEqual(result["status"], "pass", result["detail"])
        data = result["data"]
        self.assertEqual(data.get("symbolic", {}).get("engine"), "SymPy")
        self.assertTrue(data["benchmarks"]["symbolic_proper_time_invariant"])
        self.assertAlmostEqual(data["lag_s"] / 1e-23, 1.0)

    def test_causality_verifies_both_null_roots(self):
        result = run_experiment("causality_check", {"margin_s": -2})
        self.assertEqual(result["status"], "pass", result["detail"])
        data = result["data"]
        self.assertEqual(data.get("symbolic", {}).get("engine"), "SymPy")
        self.assertTrue(data["benchmarks"]["symbolic_null_boundaries"])
        self.assertEqual(data["relation"], "past-directed null")
        self.assertEqual(data["interval_s2"], 0)
        self.assertFalse(data["future_causal"])


if __name__ == "__main__":
    unittest.main()

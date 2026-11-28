"""Backward information transfer: the three one-bit checks, and that simulations never count as real transfer."""
import json
import unittest

import experiments
import judge
import ladder
import precheck
import research
from lab import idea_verdict
from test_research import JOURNAL


def run(tool, **args):
    result = experiments.run_experiment(tool, args)
    assert result["status"] == "pass", result
    return result["data"]


class OneBitCheckTests(unittest.TestCase):
    def test_entanglement_cannot_carry_a_bit(self):
        for angle in (0, 45, 90, 180):
            with self.subTest(angle=angle):
                data = run("no_signal_qubit", angle_deg=angle)
                self.assertEqual(data["signal"], 0)
                self.assertEqual(idea_verdict("no_signal_qubit", data), "ruled out")

    def test_a_bit_passes_only_in_the_short_sampling_window(self):
        for radius in (2e-35, 1e-30, 1.0):        # Photon does not fit; or the throat cannot stay open.
            with self.subTest(radius=radius):
                data = run("wormhole_bit", throat_radius_m=radius)
                self.assertFalse(data["feasible"])
                self.assertEqual(idea_verdict("wormhole_bit", data), "ruled out")
        data = run("wormhole_bit", throat_radius_m=1e-33)
        self.assertTrue(data["feasible"])                                 # Open for short sampling, photon fits.
        self.assertLess(data["max_sampling_fraction"], 1)
        self.assertLess(data["open_below_at_light_crossing_m"], data["fits_above_m"])   # Sampling over b/c: no window.
        self.assertGreater(data["open_below_m"], data["fits_above_m"])                  # Sampling at 0.01: a window.
        self.assertIn("negative energy", data["summary"])

    def test_the_throat_limit_follows_the_sampling_fraction(self):
        strict = run("wormhole_qei", throat_radius_m=1e-34)
        self.assertEqual(idea_verdict("wormhole_qei", strict), "passes")
        self.assertFalse(strict["allowed_at_light_crossing"])
        self.assertAlmostEqual(strict["boundary_short_sampling_m"] / strict["boundary_radius_m"], 1e4, places=6)
        self.assertEqual(idea_verdict("wormhole_qei", run("wormhole_qei", throat_radius_m=1e-31)), "ruled out")

    def test_a_throat_below_the_planck_length_is_outside_known_physics(self):
        for radius in (1e-36, 6e-36, 1e-35):
            with self.subTest(radius=radius):
                data = run("wormhole_bit", throat_radius_m=radius)
                self.assertTrue(data["below_planck_length"])
                self.assertFalse(data["feasible"])
                self.assertEqual(idea_verdict("wormhole_bit", data), "outside known physics")
                self.assertIn("smaller than the Planck length", data["summary"])
        self.assertTrue(run("wormhole_bit", throat_radius_m=6e-36)["throat_open"])   # The formulas alone would say open.
        self.assertFalse(run("wormhole_bit", throat_radius_m=2e-35)["below_planck_length"])
        item = {"id": 1, "entry": {"idea": "Send a bit through a tiny throat.", "idea_formula": "none"},
                "idea_result": {"tool": "wormhole_bit", "status": "pass", "verdict": "outside known physics",
                                "summary": "Too small."}}
        position = ladder.climb(item, {"idea_holds": "yes", "idea_is_known": "possibly new"})
        self.assertEqual(position["level"], 2)
        self.assertIn("below the Planck length", position["status"])
        entry = {**json.loads(JOURNAL), "idea": "Tiny throat.", "idea_check": "wormhole_bit", "idea_value": 6e-36,
                 "idea_formula": "none"}
        self.assertTrue(any("smaller than the Planck length" in p for p in precheck.problems(entry)))

    def test_postselected_loop_is_labelled_a_simulation(self):
        data = run("pctc_bit", rotation_deg=0)
        self.assertEqual((data["bit_fidelity"], data["simulation_success"], data["simulated_only"]), (1.0, 0.25, True))
        self.assertIn("no information is received before it is sent", data["summary"])
        self.assertEqual(run("pctc_bit", rotation_deg=180)["bit_fidelity"], 0.0)
        self.assertEqual(idea_verdict("pctc_bit", data), "simulated only")


class PlanckScaleTests(unittest.TestCase):
    def test_the_quantum_energy_check_never_passes_a_sub_planck_throat(self):
        data = run("wormhole_qei", throat_radius_m=6e-36)
        self.assertTrue(data["allowed"] and data["below_planck_length"])
        self.assertEqual(idea_verdict("wormhole_qei", data), "outside known physics")
        large = run("wormhole_qei", throat_radius_m=1)
        self.assertFalse(large["below_planck_length"])
        self.assertEqual(idea_verdict("wormhole_qei", large), "ruled out")
        entry = {**json.loads(JOURNAL), "idea": "Tiny throat.", "idea_check": "wormhole_qei", "idea_value": 6e-36,
                 "idea_formula": "none"}
        self.assertTrue(any("smaller than the Planck length" in p for p in precheck.problems(entry)))

    def test_an_entry_stored_as_passing_before_the_change_no_longer_climbs(self):
        item = {"id": 31, "entry": {"idea": "A Planck-scale wormhole sends one bit.", "idea_formula": "none"},
                "idea_result": {"tool": "wormhole_qei", "status": "pass", "verdict": "passes",
                                "inputs": {"throat_radius_m": 6e-36}, "summary": "The bound is satisfied."}}
        position = ladder.climb(item, {"idea_holds": "yes", "idea_is_known": "possibly new"})
        self.assertEqual(position["level"], 2)
        self.assertIn("below the Planck length", position["status"])


class LimitFixTests(unittest.TestCase):
    def test_casimir_plates_must_also_keep_the_throat_open(self):
        for radius in (6e-36, 1.0, 1e16, 1e26):
            with self.subTest(radius=radius):
                data = run("casimir_throat", throat_radius_m=radius)
                self.assertFalse(data["feasible"])
                self.assertEqual(idea_verdict("casimir_throat", data), "ruled out")
        huge = run("casimir_throat", throat_radius_m=1e16)
        self.assertTrue(huge["gap_ok"])           # The old check passed this throat ...
        self.assertFalse(huge["qei_ok"])          # ... but the quantum energy limit does not let it stay open.
        self.assertIn("no throat satisfies both", huge["summary"])

    def test_formula_with_the_wrong_number_in_front_is_caught(self):
        cases = (
            ("E = hbar*c/(2*pi*b)", "wrong factor"),                     # Entry #31: about 20 times too small.
            ("E = hbar*c/b", "units ok"),                                # An estimate: a factor of pi is a convention.
            ("rho = -pi**2*hbar*c/(720*a**4)", "units ok"),
            ("rho = pi**2*hbar*c/(240*a**4)", "wrong factor"),           # That is the pressure's number, not energy's.
            ("tau = 2*t*sqrt(1 - v**2/c**2)", "wrong factor"),           # An exact law must match exactly.
            ("tau = t*sqrt((c**2 - v**2)/c**2)", "units ok"),
            ("E = m*c**2", "units ok"),                                  # No lab formula to compare with.
        )
        for formula, verdict in cases:
            with self.subTest(formula=formula):
                data = experiments.run_formula_check(formula)["data"]
                self.assertEqual(data["verdict"], verdict, data["summary"])
        wrong = experiments.run_formula_check("E = hbar*c/(2*pi*b)")["data"]
        self.assertIn("1/19.7", wrong["summary"])
        item = {"id": 1, "entry": {"idea": "A photon through a throat.", "idea_formula": "E = hbar*c/(2*pi*b)"},
                "idea_result": {"formula": {"verdict": "wrong factor", "summary": wrong["summary"]}}}
        position = ladder.climb(item, None)
        self.assertEqual(position["level"], 1)
        self.assertIn("wrong size", position["status"])
        entry = {**json.loads(JOURNAL), "idea": "A photon through a throat.", "idea_check": "none", "idea_value": 0,
                 "idea_formula": "E = hbar*c/(2*pi*b)"}
        self.assertTrue(any("wrong size" in p for p in precheck.problems(entry)))


class SimulationIsNotTransferTests(unittest.TestCase):
    def test_a_simulated_loop_never_climbs_past_step_two(self):
        item = {"id": 1, "entry": {"idea": "Send a bit around a postselected loop.", "idea_formula": "none"},
                "idea_result": {"tool": "pctc_bit", "status": "pass", "verdict": "simulated only"}}
        position = ladder.climb(item, {"idea_holds": "yes", "idea_is_known": "possibly new"})
        self.assertEqual(position["level"], 2)
        self.assertIn("never shows a bit received before it was sent", position["status"])

    def test_check_and_fix_flags_a_simulation_used_alone(self):
        entry = {**json.loads(JOURNAL), "idea": "Loop a bit.", "idea_check": "pctc_bit", "idea_value": 0,
                 "idea_formula": "none"}
        self.assertIn("only simulates", precheck.problems(entry)[0])

    def test_past_track_is_primary_and_prompts_say_simulation_is_not_transfer(self):
        self.assertEqual(research.ROTATION.count("past"), 2)
        prompt = research.journal_prompt({"track_this_hour": "past"})
        self.assertIn("single bit be received before it was sent", prompt)
        self.assertIn("never actual backward transfer", prompt)
        self.assertIn("wormhole_bit", prompt)


class JudgeTrackTests(unittest.TestCase):
    def test_judge_is_told_the_goal_of_each_track(self):
        item = {"entry": {"idea": "Orbit a black hole.", "rationale": "Time dilation."}, "idea_result": {}}
        future = judge.judge_prompt({"idea": "Orbit a black hole.", "track": "future"}, item, None)
        past = judge.judge_prompt({"idea": "Send a bit back.", "track": "past"}, item, None)
        self.assertIn("send a person or a probe years into the future", future)
        self.assertNotIn("single bit", future)
        self.assertIn("single bit received before it was sent", past)


if __name__ == "__main__":
    unittest.main()

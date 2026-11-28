"""The three improvements to the idea writer: more past-track calculations, checked derivations, and no repeats."""
import json
import unittest

import experiments
import ladder
import precheck
import research
import scout
from lab import idea_verdict
from test_research import JOURNAL


def run(tool, **args):
    result = experiments.run_experiment(tool, args)
    assert result["status"] == "pass", result
    return result["data"]


class TimeLoopCalculatorTests(unittest.TestCase):
    def test_gott_strings_need_impossible_speeds_and_cannot_be_built(self):
        data = run("gott_strings", string_tension=1e-7)
        self.assertAlmostEqual(data["lorentz_factor_needed"], 1 / __import__("math").sin(4e-7 * __import__("math").pi), delta=1)
        self.assertGreater(data["lorentz_factor_at_bound"], 5e5)
        self.assertTrue(data["tachyonic_pair"])
        self.assertEqual(idea_verdict("gott_strings", data), "ruled out")
        heavy = run("gott_strings", string_tension=0.1)
        self.assertFalse(heavy["tension_allowed"])
        self.assertIn("microwave background", heavy["summary"])

    def test_kerr_loops_lie_behind_the_inner_horizon(self):
        data = run("kerr_ctc", spin=0.9)
        self.assertLess(data["ctc_edge_radius"], 0)
        self.assertAlmostEqual(data["outer_horizon"] * data["inner_horizon"], 0.81, places=6)
        self.assertEqual(idea_verdict("kerr_ctc", data), "outside known physics")
        self.assertFalse(run("kerr_ctc", spin=0.999)["reachable_spin"])

    def test_time_machine_forms_at_the_chronology_horizon(self):
        data = run("time_machine_horizon", mouth_speed_c=0.5)
        # Lag T(1 - 1/gamma) equals the 1 m light-crossing time.
        lag = data["trip_needed_s"] * (1 - (1 - 0.25) ** 0.5)
        self.assertAlmostEqual(lag * experiments._C, 1.0, places=6)
        self.assertIn("chronology protection", data["summary"])
        self.assertEqual(idea_verdict("time_machine_horizon", data), "outside known physics")

    def test_writers_are_offered_the_new_calculations(self):
        for tool in ("gott_strings", "kerr_ctc", "time_machine_horizon"):
            self.assertIn(tool, research.IDEA_KNOBS)
            self.assertIn(tool, research.journal_prompt({"track_this_hour": "past"}))
            self.assertIn(tool, scout.idea_prompt({}, "past"))


F = "tau = (3*hbar*G*b**2/(4*pi*c**7))**(1/4)"
STEPS = "rho = c**4/(8*pi*G*b**2); " + F


class DerivationTests(unittest.TestCase):
    def test_derivations_are_checked(self):
        cases = (
            (STEPS, "b -> 0: tau = 0", "follows"),
            (F + "; " + F, "b -> 0: tau = 0", "does not follow"),           # Starts at the answer.
            ("rho = c**4/(8*pi*G*b**2); tau = b/c", "b -> 0: tau = 0", "does not follow"),   # Ends elsewhere.
            ("rho = c**4/(8*pi*G); " + F, "b -> 0: tau = 0", "does not follow"),             # Bad units in a step.
            (STEPS, "b -> oo: tau = 0", "does not follow"),                 # tau grows without limit, not to 0.
            ("none", "none", "missing"),
            (STEPS, "none", "missing"),
        )
        for steps, limit, verdict in cases:
            with self.subTest(steps=steps, limit=limit):
                self.assertEqual(experiments.run_derivation_steps(F, steps, limit)["data"]["verdict"], verdict)

    def test_a_missing_or_failed_derivation_stops_the_idea_before_step_two(self):
        units = {"verdict": "units ok", "summary": "ok"}
        for verdict, text in (("missing", "no derivation"), ("does not follow", "derivation does not hold")):
            item = {"id": 1, "entry": {"idea": "An idea.", "idea_formula": F},
                    "idea_result": {"formula": units, "derivation": {"verdict": verdict, "summary": "x"}}}
            position = ladder.climb(item, None)
            self.assertEqual(position["level"], 1)
            self.assertIn(text, position["status"])
        older = {"id": 2, "entry": {"idea": "An older idea.", "idea_formula": F}, "idea_result": {"formula": units}}
        self.assertEqual(ladder.climb(older, None)["level"], 2)        # Entries from before the change are not penalised.

    def test_precheck_sends_a_missing_derivation_back(self):
        entry = {**json.loads(JOURNAL), "idea_derivation": "none"}
        self.assertTrue(any("missing derivation" in p for p in precheck.problems(entry)))
        self.assertFalse(any("Derivation" in p for p in precheck.problems(json.loads(JOURNAL))))

    def test_old_entries_without_the_new_fields_still_parse(self):
        old = {key: value for key, value in json.loads(JOURNAL).items() if key not in research.OPTIONAL_JOURNAL_FIELDS}
        self.assertEqual(research.parse_journal(json.dumps(old))["idea_derivation"], "none")


def dead(item_id, idea, tool, value, verdict="ruled out"):
    return {"id": item_id, "entry": {"idea": idea, "idea_check": tool, "idea_value": value, "idea_formula": "none"},
            "idea_result": {"tool": tool, "verdict": verdict, "summary": "It fails."}}


class RepeatTests(unittest.TestCase):
    def test_same_calculation_with_about_the_same_input_is_a_repeat(self):
        failed = precheck.failed_ideas([dead(19, "A Planck throat sends a photon.", "wormhole_qei", 1e-35)])
        draft = {"idea": "Pulse a dynamical Casimir cavity to open a tiny wormhole.", "idea_check": "wormhole_qei",
                 "idea_value": 6e-36}
        found = precheck.repeats(draft, failed)
        self.assertIn("journal entry #19", found[0])
        self.assertEqual(precheck.repeats({**draft, "idea_value": 1e-30}, failed), [])   # A different input.

    def test_nearby_speeds_on_either_side_of_a_threshold_are_not_repeats(self):
        failed = precheck.failed_ideas([dead(10, "Antimatter drive.", "relativistic_rocket", 0.5, "beyond today")])
        self.assertEqual(precheck.repeats({"idea": "Photon drive.", "idea_check": "relativistic_rocket",
                                           "idea_value": 1.0}, failed), [])
        self.assertTrue(precheck.repeats({"idea": "Photon drive.", "idea_check": "relativistic_rocket",
                                          "idea_value": 0.52}, failed))

    def test_same_idea_in_other_words_is_a_repeat(self):
        failed = precheck.failed_ideas([dead(5, "Stack Casimir plates inside the wormhole throat to supply "
                                                "negative energy that keeps the throat open.", "casimir_throat", 1)])
        draft = {"idea": "Supply negative energy to keep the wormhole throat open by stacking Casimir plates inside "
                         "the throat.", "idea_check": "none", "idea_value": 0}
        self.assertTrue(precheck.repeats(draft, failed))

    def test_ideas_that_passed_or_failed_only_on_a_fixable_formula_are_not_dead_ends(self):
        items = [dead(1, "A.", "black_hole_time", 5, "within reach"),
                 {"id": 2, "entry": {"idea": "B.", "idea_check": "none", "idea_value": 0},
                  "idea_result": {"verdict": "ruled out", "summary": "units"}}]
        self.assertEqual(precheck.failed_ideas(items), [])

    def test_check_and_fix_asks_for_a_new_mechanism(self):
        failed = precheck.failed_ideas([dead(19, "A tiny throat.", "wormhole_qei", 1e-35)])
        draft = {**json.loads(JOURNAL), "idea_check": "wormhole_qei", "idea_value": 1.2e-35}
        fixed = {**json.loads(JOURNAL), "idea": "Orbit a black hole.", "idea_check": "black_hole_time", "idea_value": 5}
        entry, note = precheck.check_and_fix(draft, lambda current, found: fixed, failed=failed)
        self.assertEqual(entry["idea_check"], "black_hole_time")
        self.assertIn("This repeats", note["problems"][0])


if __name__ == "__main__":
    unittest.main()

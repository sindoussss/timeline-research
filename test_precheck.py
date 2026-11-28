import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import precheck
import research
from lab import Lab
from test_research import JOURNAL, QUIET

BASE = json.loads(JOURNAL)
BAD = {**BASE, "idea": "Orbit a black hole.", "idea_check": "black_hole_time", "idea_value": 1.5,
       "idea_formula": "a = 2*E/(c*m)"}
GOOD = {**BAD, "idea_value": 3, "idea_formula": "none", "nogo_verdict": "unclear"}   # The first entry is on the past track.


class ProblemTests(unittest.TestCase):
    def test_mechanical_mistakes_are_found(self):
        found = precheck.problems(BAD)
        self.assertEqual(len(found), 2)
        self.assertIn("1.51", found[0])
        self.assertIn("units", found[1])
        self.assertEqual(precheck.problems(GOOD), [])
        self.assertEqual(precheck.problems({**BAD, "idea": "none"}), [])
        self.assertIn("cannot rule an idea out", precheck.problems({**GOOD, "idea_check": "ctc_qubit", "idea_value": 180})[0])

    def test_physics_results_are_not_mistakes(self):
        ruled_out = {**BASE, "idea": "A 1 m throat.", "idea_check": "wormhole_qei", "idea_value": 1.0,
                     "idea_formula": "rho = -hbar*c/b**4", "idea_derivation": "E = hbar*c/b; rho = -hbar*c/b**4",
                     "idea_limit": "b -> oo: rho = 0"}
        self.assertEqual(precheck.problems(ruled_out), [])
        clock = {**BASE, "idea": "Clock.", "idea_check": "new_physics", "idea_value": 0,
                 "idea_formula": "tau = t*sqrt(1 - 2*G*M/(r*c**2) - v**2/c**2)*(1 + k*v**2/c**2)"}
        self.assertEqual(precheck.problems(clock), [])
        broken = {**clock, "idea_formula": "tau = t*sqrt(1 - 2*G*M/(r*c**2) - v**2/c**2 + k*hbar/(M*c*r))"}
        self.assertIn("before the measurement test", precheck.problems(broken)[0])

    def test_check_and_fix(self):
        entry, note = precheck.check_and_fix(BAD, lambda current, found: GOOD)
        self.assertEqual((entry, note["fixed"], note["rounds"]), (GOOD, True, 1))
        entry, note = precheck.check_and_fix(GOOD, lambda current, found: self.fail("no rewrite needed"))
        self.assertIsNone(note)
        entry, note = precheck.check_and_fix(BAD, lambda current, found: (_ for _ in ()).throw(RuntimeError("rate limit")))
        self.assertEqual((entry, note["fixed"]), (BAD, False))
        worse = {**BAD, "idea_check": "ctc_qubit", "idea_value": 999}
        entry, note = precheck.check_and_fix(BAD, lambda current, found: worse)
        self.assertIs(entry, BAD)                     # A "fix" with more mistakes is not used.
        # A second round sees the half-fixed version and only what is still wrong.
        half = {**BAD, "idea_value": 3}
        seen = []
        entry, note = precheck.check_and_fix(BAD, lambda current, found: seen.append((current, found)) or
                                             (half if len(seen) == 1 else GOOD))
        self.assertEqual((entry, note["rounds"], seen[1][0]), (GOOD, 2, half))
        self.assertEqual(len(seen[1][1]), 1)
        self.assertIn("Use only these symbols", seen[1][1][0])
        prompt = precheck.fix_prompt({"track_this_hour": "future"}, BAD, ["idea_value 1.5 is outside"])
        self.assertIn("idea_value 1.5 is outside", prompt)
        self.assertIn("Do not change an input just to get past a physics limit", prompt)


class TrackTests(unittest.TestCase):
    PAST_HOUR = {"track_this_hour": "new physics", "new_physics_check_this_hour": "new_physics_past"}
    CASIMIR = "rho = -pi**2*hbar*c/(720*a**4)*(1 + k*(G*hbar/c**3)**6/a**12)"

    def test_wrong_check_on_the_new_physics_track(self):
        entry = {**BASE, "idea": "More Casimir energy.", "idea_check": "casimir_throat", "idea_value": 0,
                 "idea_formula": "tau = t*sqrt(1 - v**2/c**2)*(1 + k*v**2/c**2)"}
        found = precheck.problems(entry, self.PAST_HOUR)
        self.assertEqual(len(found), 1)
        self.assertIn("set idea_check to new_physics_past", found[0])
        self.assertIn("k, which only new_physics", precheck.problems(entry)[0])   # Other tracks: k needs a new-physics check.

    def test_lab_sets_this_hours_check_when_the_formula_fits_it(self):
        entry = {**BASE, "idea": "More Casimir energy.", "idea_check": "casimir_throat", "idea_value": 0,
                 "idea_formula": self.CASIMIR}
        saved, note = precheck.check_and_fix(entry, lambda current, found: self.fail("no rewrite needed"),
                                             context=self.PAST_HOUR)
        self.assertEqual((saved["idea_check"], saved["idea_value"]), ("new_physics_past", 0))
        self.assertTrue(note["check_set_by_lab"])
        self.assertIs(precheck.assign_check(entry, {"track_this_hour": "past"}), entry)

    def test_unreadable_formula_message_is_not_empty(self):
        entry = {**BASE, "idea": "More Casimir energy.", "idea_check": "new_physics_past", "idea_value": 0,
                 "idea_formula": "rho = -pi**2*hbar*c/(720*a**4) + k hbar/(G a**4)"}
        found = precheck.problems(entry, self.PAST_HOUR)
        self.assertIn("G*a, not G a", found[0])
        self.assertGreater(len(found[0].split("test: ")[1]), 80)


class PuzzleTests(unittest.TestCase):
    def test_puzzles_reach_the_writers(self):
        prompt = research.journal_prompt({"open_puzzles": research.puzzle_packet()})
        self.assertIn("Hubble tension", prompt)
        self.assertIn("never use a resolved one", prompt)
        self.assertTrue(all(p["sources"] and "doi" in p["sources"] for p in research.OPEN_PUZZLES))
        self.assertTrue(any(p["status"].startswith("RESOLVED") for p in research.OPEN_PUZZLES))
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            self.assertEqual(len(lab.scout._context()["open_puzzles_you_may_target"]), len(research.OPEN_PUZZLES))


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.lab = Lab(Path(self.directory.name))
        self.lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)

    def tearDown(self):
        self.lab.close()
        self.directory.cleanup()

    def test_groq_writer_fixes_its_draft_before_saving(self):
        lab = self.lab
        answers = iter([json.dumps(BAD), json.dumps(GOOD), json.dumps(GOOD)])
        with patch.object(type(lab.teacher), "enabled", new=property(lambda self: True)), \
                patch.object(lab.teacher, "_call", side_effect=lambda *a, **k: (next(answers), 0)) as call:
            self.assertTrue(lab._journal_step())
        self.assertEqual(call.call_count, 3)
        self.assertEqual(call.call_args_list[1].args[2], "journal_fix")
        self.assertEqual(call.call_args_list[2].args[2], "journal_self_check")   # Then it reads its own checks.
        saved = lab.research.last_entry()
        self.assertEqual(saved["entry"]["idea_value"], 3)
        self.assertTrue(saved["context"]["draft_check"]["fixed"])
        self.assertTrue(any("Check and fix" in event["text"] for event in lab.snapshot()["events"]))

    def test_a_draft_with_mistakes_is_not_saved_when_groq_cannot_fix_it(self):
        from teacher import TeacherError
        lab = self.lab
        calls = iter([(json.dumps(BAD), 0), TeacherError("All Groq keys are resting.")])

        def call(*args, **kwargs):
            answer = next(calls)
            if isinstance(answer, Exception):
                raise answer
            return answer

        with patch.object(type(lab.teacher), "enabled", new=property(lambda self: True)), \
                patch.object(lab.teacher, "_call", side_effect=call):
            self.assertTrue(lab._journal_step())
        self.assertIsNone(lab.research.last_entry())                     # Nothing known to be wrong was saved ...
        self.assertGreater(lab.journal_cloud_retry_at, 0)                # ... and Qwen writes the next entry.
        self.assertTrue(any("was not saved" in event["text"] for event in lab.snapshot()["events"]))

    def test_qwen_writer_fixes_its_draft_with_a_larger_window(self):
        lab = self.lab
        lab.journal_cloud_retry_at = float("inf")
        answers = iter([json.dumps(BAD), json.dumps(GOOD)])
        windows = []

        def fake(prompt, stop, schema, n_predict, ctx_size=2048):
            windows.append(ctx_size)
            return next(answers)

        with patch("lab.read_gpu_temperature", return_value=55), patch("lab.read_health", return_value=QUIET), \
                patch("learning.model_status", return_value={"available": True}), patch("research.run_model", fake):
            self.assertTrue(lab._research_gpu_job())
        saved = lab.research.last_entry()
        self.assertEqual(saved["entry"]["idea_value"], 3)
        self.assertTrue(saved["context"]["draft_check"]["fixed"])
        self.assertEqual(windows, [research.QWEN_JOURNAL_CTX] * 2)


if __name__ == "__main__":
    unittest.main()

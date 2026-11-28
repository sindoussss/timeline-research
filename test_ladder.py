import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import ladder
import teacher
from lab import Lab
from test_research import JOURNAL, QUIET

UNITS_OK = {"verdict": "units ok", "summary": "units consistent", "formula": "tau = b/c"}
SEARCHED = {"idea_is_known": "possibly new", "closest_work": "none found", "papers_searched": 5}
PASSES = {"tool": "wormhole_qei", "status": "pass", "verdict": "passes", "summary": "bound satisfied"}


def item(idea="A tiny throat might stay open.", result=None, formula="tau = b/c"):
    return {"id": 7, "at": "now", "entry": {"idea": idea, "idea_formula": formula}, "idea_result": result}


class ClimbTests(unittest.TestCase):
    def test_no_idea_is_not_on_the_ladder(self):
        self.assertIsNone(ladder.climb(item(idea="none"), None))

    def test_each_step(self):
        cases = [
            (item(result=None), None, 1, "no formula or calculation"),
            (item(result={"formula": {"verdict": "ruled out", "summary": "units clash"}}), None, 1, "does not make sense"),
            (item(result={"formula": UNITS_OK}), None, 2, "No lab calculation"),
            (item(result={**PASSES, "verdict": "ruled out", "formula": UNITS_OK}), None, 2, "ruled it out"),
            (item(result={**PASSES, "formula": UNITS_OK}), None, 3, "Waiting for the teacher"),
            (item(result={**PASSES, "formula": UNITS_OK}), {"idea_holds": "no", "idea_assessment": "violates ANEC"}, 3, "violates ANEC"),
            (item(result={**PASSES, "formula": UNITS_OK}), {"idea_holds": "yes", "idea_is_known": "well known"}, 4, "well known"),
            (item(result={**PASSES, "formula": UNITS_OK}), {"idea_holds": "yes", "idea_is_known": "possibly new"}, 5, "Worth showing"),
            # The time-loop check cannot fail, so on its own it never counts as surviving known limits.
            (item(result={"tool": "ctc_qubit", "status": "pass", "verdict": "quantum-only", "formula": UNITS_OK}),
             {"idea_holds": "yes", "idea_is_known": "possibly new"}, 2, "cannot rule an idea out"),
            (item(result={"tool": "ctc_qubit", "status": "pass", "verdict": "consistent", "formula": UNITS_OK}),
             None, 2, "how the loop is made"),
        ]
        for entry, verdict, level, text in cases:
            with self.subTest(level=level, text=text):
                position = ladder.climb(entry, verdict, SEARCHED)
                self.assertEqual(position["level"], level)
                self.assertIn(text, position["status"])
                self.assertEqual(position["worth_showing"], level == 5)

    def test_step_five_needs_a_search_of_earlier_papers(self):
        teacher = {"idea_holds": "yes", "idea_is_known": "possibly new"}
        waiting = ladder.climb(item(result={**PASSES, "formula": UNITS_OK}), teacher)
        self.assertEqual(waiting["level"], 4)
        self.assertIn("Waiting for the search of earlier papers", waiting["status"])
        self.assertEqual(ladder.climb(item(result={**PASSES, "formula": UNITS_OK}), teacher, SEARCHED)["level"], 5)

    def test_never_claims_more_than_step_five(self):
        position = ladder.climb(item(result={**PASSES, "formula": UNITS_OK}), {"idea_holds": "yes", "idea_is_known": "possibly new"})
        summary = ladder.plain_summary(position, item(result=PASSES), {"idea_assessment": "plausible"})
        self.assertIn("**not** a discovery", summary)
        self.assertIn("8. Confirmed by experiment: not done", summary)

    def test_old_teacher_results_default_safely(self):
        parsed = teacher.parse_journal(json.dumps({"verdict": "agree", "physics_errors": "none",
                                                   "idea_assessment": "ok", "advice": "a"}))
        self.assertEqual((parsed["idea_holds"], parsed["idea_is_known"]), ("no idea", "no idea"))


class LadderFlowTests(unittest.TestCase):
    def test_step_five_is_flagged_with_a_summary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "groq-key.txt").write_text("gsk_" + "a" * 40, encoding="utf-8")
            with closing(Lab(Path(directory))) as lab, patch("lab.read_gpu_temperature", return_value=55):
                lab.journal_cloud_retry_at = float("inf")  # Use the Qwen backup writer.
                lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
                # An orbit around a huge black hole passes its calculation; the idea's formula has consistent units.
                entry = {**json.loads(JOURNAL), "idea_check": "black_hole_time", "idea_value": 5}
                with patch("lab.read_health", return_value=QUIET), \
                        patch("learning.model_status", return_value={"available": True}), \
                        patch("research.run_model", return_value=json.dumps(entry)):
                    lab._research_gpu_job()
                position = lab.ladders()[0]
                self.assertEqual(position["level"], 3, position)
                verdict = {"verdict": "agree", "physics_errors": "none", "idea_assessment": "Consistent at Planck scale.",
                           "advice": "Keep going.", "idea_holds": "yes", "idea_is_known": "possibly new"}
                lab.teacher.after = 0
                with patch("teacher.call_groq", return_value=json.dumps(verdict)):
                    lab.teacher.step("now")
                lab._note_ladder()
                self.assertEqual(lab.ladders()[0]["level"], 4)     # Waits for the search of earlier papers.
                novelty = {"idea_is_known": "possibly new", "closest_work": "none", "reason": "No match."}
                with patch.object(lab.scout, "_related", return_value=[{"title": "A", "year": 2020, "abstract": "x"}]), \
                        patch("teacher.call_groq", return_value=json.dumps(novelty)):
                    self.assertTrue(lab._novelty_step())
                lab._note_ladder()
                self.assertEqual(lab.ladders()[0]["level"], 5)
                self.assertEqual(lab.ladders()[0]["novelty"]["papers_searched"], 1)
                files = list((Path(directory) / "worth-showing").glob("idea-journal-*.md"))
                self.assertEqual(len(files), 1)
                self.assertTrue(any("step 5 of 8" in item["text"] for item in lab.health_report()))
                snapshot = lab.snapshot()
                self.assertEqual(len(snapshot["ladder"]["steps"]), 8)
                lab._note_ladder()  # Announced only once.
                announcements = [row for row in snapshot["events"] if "reached step 5" in row["text"]]
                self.assertLessEqual(len(announcements), 1)


if __name__ == "__main__":
    unittest.main()

"""The self-check loop, and the case for and against travel to the past."""
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import case
import precheck
import research
import selfcheck
from lab import Lab, idea_verdict, timestamp
from test_research import JOURNAL


class SelfCheckTests(unittest.TestCase):
    def test_preview_runs_the_drafts_own_checks(self):
        results = selfcheck.preview(json.loads(JOURNAL), idea_verdict)
        self.assertEqual([r["check"] for r in results], ["wormhole_qei", "formula", "derivation"])
        self.assertEqual(results[0]["verdict"], "ruled out")             # A 1 m throat cannot stay open.
        self.assertEqual(results[2]["verdict"], "follows")
        self.assertEqual(selfcheck.preview({**json.loads(JOURNAL), "idea": "none"}, idea_verdict), [])

    def test_a_revision_is_kept_only_when_it_is_no_worse(self):
        draft = json.loads(JOURNAL)
        better = {**draft, "learned": "The QEI check rules a 1 m throat out [lab check]; the idea is recorded as ruled out."}
        worse = {**draft, "learned": "Changed.", "idea_value": 1e-40}       # Outside the calculator's range.
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            for revision, kept in ((better, True), (worse, False), (draft, False)):
                with self.subTest(kept=kept), \
                        patch.object(lab.teacher, "_call", return_value=(json.dumps(revision), 0)):
                    context = {"track_this_hour": "future"}
                    saved = lab._self_check(draft, context, [])
                    self.assertEqual(saved["learned"] == revision["learned"] and saved["idea_value"] == revision["idea_value"]
                                     and revision is not draft, kept)
                    self.assertEqual(context["self_check"]["revised"], kept)
                    self.assertTrue(context["self_check"]["results"])
                    if revision is worse:
                        self.assertTrue(context["self_check"]["rejected"])     # The revision broke a quick check.
            self.assertTrue(any("Self-check" in event["text"] for event in lab.snapshot()["events"]))

    def test_changed_fields(self):
        self.assertEqual(selfcheck.changed_fields({"idea": "a", "learned": "x"}, {"idea": "b", "learned": "x"}), ["idea"])


class CaseTests(unittest.TestCase):
    def test_the_arguments_are_taken_in_turn_and_the_answer_stays_open(self):
        self.assertEqual(case.item_for(0)["id"], case.AGAINST[0]["id"])
        self.assertEqual(case.item_for(len(case.AGAINST))["id"], case.AGAINST[0]["id"])
        summary = case.summary([{"item": "gott", "verdict": "holds", "entry": 5, "checked": True},
                                {"item": "chronology-protection", "verdict": "has a loophole", "entry": 7, "checked": False}])
        self.assertTrue(summary["answer"].startswith("Not proven either way"))
        self.assertEqual((summary["examined"], summary["holds_checked"], summary["loopholes_checked"]), (2, 1, 0))
        gott = next(row for row in summary["against"] if row["id"] == "gott")
        self.assertEqual((gott["verdict"], gott["checked"]), ("holds", True))
        self.assertTrue(all(row["sources"] for row in summary["against"]))

    def test_past_entries_examine_one_argument_and_must_give_a_verdict(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            first = lab.research.case_item()
            self.assertEqual(first["id"], case.AGAINST[0]["id"])
            entry = {**json.loads(JOURNAL), "nogo_verdict": "unclear"}
            lab.research.save_entry(timestamp(), entry, {"track_this_hour": "past", "case_item_this_hour": first}, 0)
            self.assertEqual(lab.research.case_item()["id"], case.AGAINST[1]["id"])     # The next argument.
            entry_id = lab.research.last_entry()["id"]
            self.assertEqual(lab.research.case_assessments({entry_id}),
                             [{"entry": entry_id, "verdict": "unclear", "item": first["id"], "checked": True,
                               "result": {"tool": None, "verdict": None, "summary": None}}])
            self.assertEqual(lab.snapshot()["case"]["examined"], 1)
        missing = precheck.problems(json.loads(JOURNAL), {"case_item_this_hour": case.prompt_item(case.AGAINST[0])})
        self.assertTrue(any("nogo_verdict" in problem for problem in missing))

    def test_old_entries_read_without_a_verdict_and_bad_verdicts_are_rejected(self):
        old = {key: value for key, value in json.loads(JOURNAL).items() if key != "nogo_verdict"}
        self.assertEqual(research.parse_journal(json.dumps(old))["nogo_verdict"], "none")
        with self.assertRaises(ValueError):
            research.parse_journal(json.dumps({**old, "nogo_verdict": "proven possible"}))

    def test_prompts_frame_the_question_both_ways(self):
        prompt = research.journal_prompt({"track_this_hour": "past"})
        self.assertIn("proving this either way with evidence", prompt)
        self.assertIn("we hope it is possible", prompt)


if __name__ == "__main__":
    unittest.main()

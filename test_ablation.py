"""The ablation experiment: shared drafts, four pipelines, one scoring, resumable, and a report."""
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import ablation
from lab import Lab, timestamp
from test_precheck import BAD, GOOD
from test_research import JOURNAL


class AblationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)         # Runs after the experiment closes its databases.
        data = Path(self.directory.name)
        with closing(Lab(data)) as lab:
            for n in range(3):
                lab.research.save_entry(timestamp(), {**json.loads(JOURNAL), "idea": f"Idea {n}."},
                                        {"track_this_hour": "future", "draft_check": {"fixed": True}}, 0)
        self.data = data

    def test_shared_drafts_four_pipelines_and_a_report(self):
        experiment = ablation.Experiment(self.data, gap=0, log=lambda *a: None)
        self.addCleanup(experiment.close)
        # The writer drafts with a mistake; every fix and revision returns the corrected entry.
        answers = {"ablation_draft": BAD, "ablation_fix": GOOD, "ablation_self_check": GOOD,
                   "ablation_plain": {**BAD, "idea": "none"},
                   "ablation_review": {"verdict": "agree", "physics_errors": "none", "idea_assessment": "Fine.",
                                       "advice": "Keep going."}}
        calls = []

        def fake(prompt, schema, name, max_tokens=None, model=None):
            calls.append(name)
            return json.dumps(answers[name]), 0

        with patch.object(experiment.teacher, "_call", side_effect=fake):
            experiment.run(2, with_review=True)
        self.assertEqual(calls.count("ablation_draft"), 2)             # One shared draft per context.
        report = experiment.report()
        self.assertEqual(report["contexts"], 2)
        raw, fixed = report["configs"]["raw"], report["configs"]["fix_full"]
        self.assertGreater(raw["mean_mistakes"], fixed["mean_mistakes"])   # Check and fix removes the mistakes.
        self.assertEqual(fixed["clean_share"], 1.0)
        self.assertEqual(raw["mean_extra_calls"], 0)
        self.assertEqual(fixed["checker_agreement"], 1.0)
        plain = report["configs"]["plain"]
        self.assertEqual(plain["no_idea_share"], 1.0)                     # The baseline is scored on the same terms,
        self.assertEqual(plain["clean_share"], 0.0)                       # and saying nothing is never clean.
        self.assertEqual(plain["mean_extra_calls"], 1)
        self.assertGreater(fixed["fewer_than_plain"]["mean"], 0)
        self.assertIsNotNone(fixed["ci95"])
        prompt = ablation.plain_prompt({"track_this_hour": "past", "lab_memory": ["rule: SECRET-RULE"]})
        self.assertNotIn("SECRET-RULE", prompt)                           # No lab lessons reach the baseline.
        self.assertIn("past", prompt)
        self.assertIn("units or symbols", raw["mistakes_by_kind"])
        stored = json.loads(experiment.db.execute("SELECT context FROM contexts LIMIT 1").fetchone()[0])
        self.assertNotIn("draft_check", stored)                        # Post-hoc context keys are removed.

        # The dashboard's Results page reads the same report, read-only.
        with closing(Lab(self.data)) as lab:
            results = lab.results()
        self.assertEqual(results["ablation"]["contexts"], 2)
        self.assertEqual(results["ablation"]["configs"]["fix_full"]["mean_score"], fixed["mean_score"])
        self.assertEqual(results["harness"], [])

        # A second run resumes: nothing is drafted or reviewed again.
        with patch.object(experiment.teacher, "_call", side_effect=fake):
            calls.clear()
            experiment.run(2, with_review=True)
        self.assertEqual(calls, [])


class TooLargeTests(unittest.TestCase):
    def test_a_too_large_request_is_retried_with_a_smaller_answer_allowance(self):
        with tempfile.TemporaryDirectory() as directory:
            with closing(Lab(Path(directory))):
                pass
            experiment = ablation.Experiment(directory, gap=0, log=lambda *a: None)
            seen = []

            def fake(prompt, schema, name, max_tokens=None, model=None):
                seen.append(max_tokens)
                if max_tokens > ablation.SMALL_ANSWER:
                    raise ablation.teacher.TeacherError("Groq returned HTTP 413.")
                return "{}", 0
            try:
                with patch.object(experiment.teacher, "_call", side_effect=fake):
                    self.assertEqual(experiment.call("p", {}, "n"), "{}")
            finally:
                experiment.close()
            self.assertEqual(seen, [4000, ablation.SMALL_ANSWER])


if __name__ == "__main__":
    unittest.main()

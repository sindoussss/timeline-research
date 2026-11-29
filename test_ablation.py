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
        self.assertIn("units or symbols", raw["mistakes_by_kind"])
        stored = json.loads(experiment.db.execute("SELECT context FROM contexts LIMIT 1").fetchone()[0])
        self.assertNotIn("draft_check", stored)                        # Post-hoc context keys are removed.

        # A second run resumes: nothing is drafted or reviewed again.
        with patch.object(experiment.teacher, "_call", side_effect=fake):
            calls.clear()
            experiment.run(2, with_review=True)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()

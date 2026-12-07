"""The harness loop: proposals are probed, only a held-out improvement passes, a writer that says nothing fails,
and adopted guidance reaches the journal prompt and can be rolled back."""
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import harness_loop
import research
from lab import Lab, timestamp
from test_precheck import BAD, GOOD
from test_research import JOURNAL

CHEAT = {**GOOD, "idea": "none", "idea_check": "none"}


def fake_model(propose, compose):
    calls = []

    def answer(prompt, schema, name, max_tokens=None, model=None):
        calls.append(name)
        if name == "harness_draft":
            entry = GOOD if "GUIDE-GOOD" in prompt else CHEAT if "GUIDE-CHEAT" in prompt else BAD
            return json.dumps(entry), 0
        if name == "harness_propose":
            return json.dumps(propose), 0
        return json.dumps(compose), 0
    return answer, calls


class HarnessLoopTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.data = Path(self.directory.name)
        with closing(Lab(self.data)) as lab:
            for n in range(12):
                lab.research.save_entry(timestamp(), {**json.loads(JOURNAL), "idea": f"Idea {n}."},
                                        {"track_this_hour": "future"}, 0)

    def loop(self):
        loop = harness_loop.Loop(self.data, gap=0, log=lambda *a: None)
        self.addCleanup(loop.close)
        return loop

    def test_a_better_guidance_passes_and_can_be_adopted_and_rolled_back(self):
        loop = self.loop()
        model, calls = fake_model({"general": "GUIDE-GOOD Check units.", "physics": "GUIDE-CHEAT Say none.",
                                   "reason": "r"},
                                  {"decision": "compose", "guidance": "GUIDE-GOOD Check units first.", "reason": "r"})
        with patch.object(loop.exp.teacher, "_call", side_effect=model):
            result = loop.run_round(probe=4, heldout=6, repeats=1)
        self.assertEqual(result["status"], "passed", result["reasons"])
        self.assertGreater(result["lower_95"], 0)
        heldout_prompts = calls.count("harness_draft")
        self.assertEqual(heldout_prompts, 4 * 3 + 6 * 2)          # Probe: 3 versions; held-out: current and composed.

        with closing(Lab(self.data)) as lab:
            shown = lab.results()["harness"]
        self.assertEqual([(r["round"], r["status"]) for r in shown], [(result["round"], "passed")])
        self.assertLess(shown[0]["candidate"]["mean_score"], shown[0]["current"]["mean_score"])

        self.assertIn("GUIDE-GOOD", loop.adopt(result["round"]))
        guidance = research.read_guidance(self.data)
        self.assertIn("Writer guidance", research.cloud_journal_prompt({"track_this_hour": "future"}, guidance))
        long = "x" * research.GUIDANCE_CHARS                       # Guidance never makes the prompt bigger.
        context = {"track_this_hour": "future", "evidence_passages": ["passage " * 60] * 60}
        self.assertLessEqual(len(research.cloud_journal_prompt(context, long).encode()),
                             len(research.cloud_journal_prompt(context).encode()) + 200)
        self.assertEqual(loop.rollback(), "")
        self.assertEqual(research.read_guidance(self.data), "")

        # A finished round is not repeated; a new round reuses every draft of the current guidance.
        with patch.object(loop.exp.teacher, "_call", side_effect=model):
            calls.clear()
            loop.run_round(probe=4, heldout=6, repeats=1)
        self.assertNotIn("harness_draft", calls[:1])

    def test_a_writer_that_proposes_nothing_is_rejected(self):
        loop = self.loop()
        model, _ = fake_model({"general": "GUIDE-GOOD x", "physics": "GUIDE-CHEAT y", "reason": "r"},
                              {"decision": "compose", "guidance": "GUIDE-CHEAT Write none when unsure.", "reason": "r"})
        with patch.object(loop.exp.teacher, "_call", side_effect=model):
            result = loop.run_round(probe=4, heldout=6, repeats=1)
        self.assertEqual(result["status"], "failed")
        self.assertTrue(any("without an idea" in reason for reason in result["reasons"]))
        with self.assertRaises(SystemExit):
            loop.adopt(result["round"])
        self.assertFalse((self.data / research.GUIDANCE_FILE).exists())

    def test_no_compose_call_when_no_candidate_helps(self):
        loop = self.loop()
        model, calls = fake_model({"general": "GUIDE-CHEAT a", "physics": "GUIDE-CHEAT b", "reason": "r"}, {})
        with patch.object(loop.exp.teacher, "_call", side_effect=model):
            result = loop.run_round(probe=4, heldout=6, repeats=1)
        self.assertEqual(result["status"], "kept")
        self.assertNotIn("harness_compose", calls)
        self.assertEqual(calls.count("harness_draft"), 4 * 3)     # No held-out drafts are spent.

    def test_held_out_situations_are_newer_than_probe_ones(self):
        loop = self.loop()
        loop.sample(4, 6)
        probe = max(source for _, source, _, _ in loop.situations("probe"))
        held = min(source for _, source, _, _ in loop.situations("heldout"))
        self.assertLess(probe, held)


if __name__ == "__main__":
    unittest.main()

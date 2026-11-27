import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import experiments
import research
from lab import Lab
from test_research import JOURNAL, QUIET
from workflow import TOPICS, followup_cases, verify_case

NEW_TOOLS = ("wormhole_qei", "casimir_throat", "ctc_qubit", "warp_wall_qei")


class IdeaToolTests(unittest.TestCase):
    def test_every_new_topic_passes_its_separate_reference(self):
        for topic in (t for t in TOPICS if t.tool in NEW_TOOLS):
            for case in (topic.case, topic.control):
                with self.subTest(tool=topic.tool, case=case):
                    inputs = experiments.validate_experiment(topic.tool, case)
                    result = experiments.run_experiment(topic.tool, inputs)
                    self.assertEqual(result["status"], "pass", result)
                    self.assertTrue(verify_case(topic.tool, inputs, result)["passed"])

    def test_known_physics_conclusions(self):
        metre = experiments.run_experiment("wormhole_qei", {"throat_radius_m": 1})["data"]
        self.assertFalse(metre["allowed"])
        self.assertAlmostEqual(metre["boundary_radius_m"] / experiments._PLANCK_LENGTH, 0.4886, places=3)
        tiny = experiments.run_experiment("wormhole_qei", {"throat_radius_m": 1e-36})["data"]
        self.assertTrue(tiny["allowed"])
        flip = experiments.run_experiment("ctc_qubit", {"rotation_deg": 180})["data"]
        self.assertEqual((flip["classical_consistent"], flip["deutsch_consistent"]), (False, True))
        self.assertTrue(experiments.run_experiment("ctc_qubit", {"rotation_deg": 360})["data"]["classical_consistent"])
        self.assertFalse(experiments.run_experiment("casimir_throat", {"throat_radius_m": 1})["data"]["feasible"])

    def test_new_tools_appear_in_the_catalog_and_offer_followups(self):
        ids = {tool["id"] for tool in experiments.tool_catalog()}
        self.assertTrue(set(NEW_TOOLS) <= ids)
        offered = followup_cases("ctc_qubit", {"rotation_deg": 90}).values()
        self.assertEqual(sorted(case["rotation_deg"] for case in offered), [0, 180])


class IdeaCheckFlowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("lab.read_gpu_temperature", return_value=55))

    def write_entry(self, lab, entry):
        lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval 0.5625 s^2.", {}, manual=True)
        with patch("lab.read_health", return_value=QUIET), \
                patch("learning.model_status", return_value={"available": True}), \
                patch("research.run_model", return_value=json.dumps(entry)):
            self.assertTrue(lab._research_gpu_job())
        return lab.research.last_entry()

    def test_out_of_range_value_is_recorded_as_not_run(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            entry = self.write_entry(lab, {**json.loads(JOURNAL), "idea_check": "ctc_qubit", "idea_value": 9999})
            self.assertEqual(entry["idea_result"]["status"], "not run")

    def test_no_idea_runs_no_check(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            entry = self.write_entry(lab, {**json.loads(JOURNAL), "idea": "none", "idea_check": "none", "idea_value": 0})
            self.assertIsNone(entry["idea_result"])

    def test_next_entry_sees_the_previous_check(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            self.write_entry(lab, json.loads(JOURNAL))
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Another check.", {}, manual=True)
            # The next entry on the same track judges the idea.
            same_track = research.entry_track(lab.research.last_entry())
            with patch.object(lab.research, "journal_track", return_value=same_track):
                context = lab.research.journal_context("", lab.cycles)
            self.assertIn("cannot stay open", context["previous_idea_check"])


class ReviewDedupTests(unittest.TestCase):
    def test_same_inputs_are_not_reviewed_twice(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            data = {"inputs": {"height_m": 10, "duration_s": 86400}}
            first = lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Offset.", data)
            self.assertEqual(lab._pending_reviews(), [first])
            lab.learning.save_review("now", {"id": first, "name": "gravity_clock"}, "focus",
                                     {"note": "n", "lesson": "l", "next_check": "x"}, [])
            lab._write(pending_review=[])
            lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Offset again.", data)
            self.assertEqual(lab._pending_reviews(), [])  # Already reviewed with these inputs.
            changed = lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Other height.",
                                       {"inputs": {"height_m": -10, "duration_s": 86400}})
            self.assertEqual(lab._pending_reviews(), [changed])


if __name__ == "__main__":
    unittest.main()

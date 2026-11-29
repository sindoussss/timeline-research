"""A claimed loophole in an argument against travel to the past must face the measurements."""
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import case
import consistency
import experiments
import ladder
import precheck
from lab import Lab, idea_verdict, timestamp
from test_research import JOURNAL

NO_SIGNALLING = case.prompt_item(case.AGAINST[0])


class CalculatorTests(unittest.TestCase):
    def test_nonlinearity_is_bounded_by_atomic_spin_tests(self):
        small = experiments.run_experiment("nonlinear_qm", {"nonlinearity_hz": 1e-6})
        large = experiments.run_experiment("nonlinear_qm", {"nonlinearity_hz": 1e-3})
        self.assertEqual((small["status"], large["status"]), ("pass", "pass"))      # Reference checks hold.
        self.assertEqual((idea_verdict("nonlinear_qm", small["data"]), idea_verdict("nonlinear_qm", large["data"])),
                         ("bounded", "ruled out"))
        self.assertEqual(small["data"]["bound_hz"], 3.8e-6)                            # Majumder et al. (1990).
        self.assertAlmostEqual(small["data"]["time_at_bound_s"], 1 / (2 * 3.141592653589793 * 3.8e-6), delta=1)

    def test_born_rule_departure_is_bounded_by_interferometers(self):
        self.assertEqual(idea_verdict("born_rule", experiments.run_experiment("born_rule", {"sorkin_kappa": 1e-5})["data"]),
                         "bounded")
        ruled = experiments.run_experiment("born_rule", {"sorkin_kappa": 1e-2})["data"]
        self.assertEqual(idea_verdict("born_rule", ruled), "ruled out")
        self.assertIn("Kauten et al. (2017)", ruled["summary"])


class ReferenceCheckTests(unittest.TestCase):
    def test_every_idea_calculator_has_a_reference_check(self):
        import research
        from workflow import verify_case
        for tool, knob in research.IDEA_KNOBS.items():
            with self.subTest(tool=tool):
                inputs = {name: field["default"] for name, field in experiments._TOOLS[tool][3].items()}
                result = experiments.run_experiment(tool, inputs)
                verdict = verify_case(tool, inputs, result)          # Must not raise for any calculator.
                self.assertTrue(verdict["passed"], verdict["summary"])


class CaseTests(unittest.TestCase):
    def test_a_loophole_claim_must_name_a_measurement_test(self):
        draft = {**json.loads(JOURNAL), "nogo_verdict": "has a loophole"}
        found = precheck.problems(draft, {"case_item_this_hour": NO_SIGNALLING})
        self.assertTrue(any("nonlinear_qm or born_rule" in problem for problem in found))
        tested = {**draft, "idea_check": "nonlinear_qm", "idea_value": 1e-6, "idea_formula": "none"}
        self.assertFalse(any("Test it against measurements" in p for p in precheck.problems(
            tested, {"case_item_this_hour": NO_SIGNALLING})))
        untestable = case.prompt_item(next(a for a in case.AGAINST if a["id"] == "krw"))
        self.assertEqual(untestable["loophole_tests"], [])
        self.assertTrue(untestable["untestable_because"])

    def test_the_case_table_reports_what_measurements_say(self):
        bounded = {"item": "no-signalling", "verdict": "has a loophole",
                   "result": {"tool": "nonlinear_qm", "verdict": "bounded", "summary": "Below 3.8e-06 Hz."}}
        self.assertEqual(case.loophole_status(bounded)["status"], "open only below a measured bound")
        self.assertEqual(case.loophole_status({**bounded, "result": {"tool": "nonlinear_qm", "verdict": "ruled out"}})
                         ["status"], "closed by measurement")
        self.assertEqual(case.loophole_status({**bounded, "result": {}})["status"], "not tested against measurements")
        self.assertEqual(case.loophole_status({"item": "kerr-interior", "verdict": "has a loophole"})["status"],
                         "untestable today")
        self.assertIsNone(case.loophole_status({**bounded, "verdict": "holds"}))
        row = next(r for r in case.summary([{**bounded, "entry": 39, "checked": False}])["against"]
                   if r["id"] == "no-signalling")
        self.assertEqual(row["loophole"]["status"], "open only below a measured bound")

    def test_a_bounded_loophole_stops_at_step_2(self):
        item = {"id": 1, "entry": {**json.loads(JOURNAL), "idea": "A nonlinear term lets Alice signal.",
                                   "idea_formula": "none"},
                "idea_result": {"tool": "nonlinear_qm", "status": "pass", "verdict": "bounded", "summary": "Bounded."}}
        position = ladder.climb(item, None, None, None)
        self.assertEqual(position["level"], 2)
        self.assertIn("only below a bound", position["stopped"])

    def test_only_past_entries_keep_a_case_verdict(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            saved = lab.research.save_entry(timestamp(), {**json.loads(JOURNAL), "nogo_verdict": "unclear"},
                                            {"track_this_hour": "future"}, 0)
            self.assertEqual(saved["entry"]["nogo_verdict"], "none")

    def test_stated_sizes_are_read(self):
        self.assertEqual(consistency.stated_inputs("nonlinearity_hz", "a nonlinear shift of 2 µHz")[0][0], 2e-6)
        self.assertEqual(consistency.stated_inputs("sorkin_kappa", "third-order interference κ = 1e-5")[0][0], 1e-5)


if __name__ == "__main__":
    unittest.main()

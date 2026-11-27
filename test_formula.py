import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import experiments
import teacher
from lab import Lab
from test_research import JOURNAL, QUIET


class FormulaCheckerTests(unittest.TestCase):
    def test_published_formulas_pass_with_the_expected_scaling(self):
        result = experiments.run_formula_check("tau = (3*hbar*G*b**2/(4*pi*c**7))**(1/4)")
        self.assertEqual(result["status"], "pass", result)
        self.assertAlmostEqual(result["data"]["scaling"]["b"], 0.5, places=3)

    def test_ln_and_atanh_are_understood(self):
        # Relativistic rocket: speed reached for a mass ratio x and exhaust speed v.
        result = experiments.run_formula_check("t = L/(c*tanh(v/c*ln(1 + x)))")
        self.assertEqual(result["status"], "pass", result)
        # ln of a ratio below 1 is negative, so the time comes out negative and is caught.
        self.assertIn("non-positive", experiments.run_formula_check("t = L/(c*tanh(v/c*ln(x)))")["detail"])
        result = experiments.run_formula_check("x = exp(c/v*atanh(v/c))")
        self.assertEqual(result["status"], "pass", result)
        result = experiments.run_formula_check("x = atanh(v)")
        self.assertEqual(result["data"]["verdict"], "ruled out")
        self.assertIn("atanh()", result["detail"])

    def test_greek_letters_are_read_as_their_names(self):
        # Formulas gpt-oss wrote in journal entries #12, #16 and #17.
        for formula in ("τ = t*sqrt(1-2*G*M/(r*c^2))", "ρ = -x·ħ·c / r^4", "rho = -(pi^2/90)*ħ*c/r^4",
                        "t = 2πr/v", "ω = v/r"):
            with self.subTest(formula=formula):
                self.assertEqual(experiments.run_formula_check(formula)["status"], "pass")
        self.assertEqual(experiments.run_formula_check("τ = 2π")["data"]["verdict"], "ruled out")

    def test_unit_and_sanity_errors_are_ruled_out(self):
        for formula, reason in (("t = L/v + b", "different units"), ("E = M*c**2*exp(v)", "exp()"),
                                ("tau = -b/c", "non-positive"), ("rho = c**4/(8*pi*G*b)", "units of")):
            with self.subTest(formula=formula):
                result = experiments.run_formula_check(formula)
                self.assertEqual(result["data"]["verdict"], "ruled out")
                self.assertIn(reason, result["detail"])

    def test_only_allowed_tokens_reach_the_parser(self):
        for formula in ("t = __import__('os')", "t = L.__class__", "t = L; v = 1", "c = 1", "x"):
            with self.subTest(formula=formula):
                result = experiments.run_formula_check(formula)
                self.assertEqual(result["status"], "fail")
                self.assertEqual(result["data"]["verdict"], "unreadable")


class FormulaJournalFlowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("lab.read_gpu_temperature", return_value=55))

    def write(self, lab, entry):
        lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
        with patch("lab.read_health", return_value=QUIET), \
                patch("learning.model_status", return_value={"available": True}), \
                patch("research.run_model", return_value=json.dumps(entry)), patch("research.JOURNAL_INTERVAL", 0):
            lab.review_after = lab.review_retry_at = 0
            self.assertTrue(lab._research_gpu_job())
        return lab.research.last_entry()

    def test_passing_formula_is_logged_and_offered_back(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            entry = self.write(lab, json.loads(JOURNAL))
            formula = entry["idea_result"]["formula"]
            self.assertEqual(formula["verdict"], "units ok")
            self.assertTrue(any(t["name"] == "formula_check" for t in lab.snapshot()["tests"]))
            self.assertIn("**Formula.**", lab.journal_path.read_text(encoding="utf-8"))
            context = lab.research.journal_context("", lab.cycles)
            self.assertEqual(context["surviving_formulas"][0]["formula"], formula["formula"])

    def test_formula_only_idea_and_ruled_out_formula(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            entry = self.write(lab, {**json.loads(JOURNAL), "idea_check": "none", "idea_formula": "t = L/v + b"})
            self.assertEqual(entry["idea_result"]["verdict"], "ruled out")
            self.assertEqual(lab.research.surviving_formulas(), [])

    def test_teacher_sees_the_lab_checks(self):
        prompt = teacher.journal_request({"context": {}, "entry": {"idea_formula": "E = M*c**2"},
                                          "idea_result": {"formula": {"verdict": "units ok"}}})
        self.assertIn("lab_checks_of_the_idea", prompt)
        self.assertIn("units ok", prompt)


if __name__ == "__main__":
    unittest.main()

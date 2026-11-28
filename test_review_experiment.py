import json
import random
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

import learning
from lab import Lab
from workflow import TOPICS


QUIET = {"ac_power": True, "cpu_util": 8}
BOILERPLATE = "A reusable research practice is to systematically vary one assumption at a time and compare predictions."


def no_search():
    return (patch("papers.search_papers", return_value=[]), patch("papers.search_arxiv", return_value=[]),
            patch("papers.search_openalex", return_value=[]), patch("papers.search_semantic_scholar", return_value=[]),
                  patch("papers.fetch_abstracts", return_value={}))


class ScoringTests(unittest.TestCase):
    check = {"detail": "At 10 m over 1 s, the calculated offset is +1.090 ps.", "data": json.dumps({"inputs": {"height_m": 10}})}

    def test_grounded_note_cites_numbers_from_the_check(self):
        draft = {"note": "The 10 m result assumes uniform gravity.", "lesson": "Try new heights.", "next_check": "x"}
        self.assertTrue(learning.score_review(draft, self.check, [], {}, [])["grounded"])
        draft["note"] = "This is generally interesting."
        self.assertFalse(learning.score_review(draft, self.check, [], {}, [])["grounded"])

    def test_repeated_boilerplate_lesson_is_not_novel(self):
        draft = {"note": "n", "lesson": BOILERPLATE + " again", "next_check": "x"}
        score = learning.score_review(draft, self.check, [BOILERPLATE], {}, [])
        self.assertFalse(score["novel_lesson"])
        self.assertIsNone(score["runnable"])

    def test_fraction_ignores_signals_that_do_not_apply(self):
        self.assertEqual(learning.score_fraction(
            {"grounded": True, "novel_lesson": False, "runnable": None, "followup_passed": None}), 0.5)

    def test_arms_split_only_when_lessons_exist(self):
        self.assertEqual(learning.choose_arm([]), "no_lessons_saved")
        arms = {learning.choose_arm([{"id": 1}], random.Random(seed)) for seed in range(20)}
        self.assertEqual(arms, {"with_lessons", "without_lessons"})


class ExperimentFlowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("lab.read_gpu_temperature", return_value=55))

    def review(self, lab, check, draft):
        with (patch("lab.read_health", return_value=QUIET),
              patch("learning.model_status", return_value={"available": True}),
              patch("learning.run_model", return_value=json.dumps(draft)) as model):
            lab.review_after = 0
            code, result = lab.review_check(check, "")
        self.assertEqual(code, 200, result)
        return result["review"], model.call_args.args[0]

    def test_without_lessons_arm_omits_lessons_and_summary_counts_it(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Offset at 10 m.", {}, manual=True)
            draft = {"note": "Assumes 10 m.", "lesson": "Record the gravity model used.", "next_check": "Repeat."}
            first, _ = self.review(lab, check, draft)
            self.assertEqual(first["arm"], "no_lessons_saved")
            self.assertEqual(lab.learning.approve("now", first["id"], draft["lesson"])[0], 200)
            with patch("learning.choose_arm", return_value="without_lessons"):
                second, prompt = self.review(lab, check, {**draft, "lesson": "Compare against a second clock."})
            self.assertNotIn("Record the gravity model used.", prompt)
            self.assertEqual(second["used_lessons"], [])
            self.assertEqual(lab.snapshot()["learning"]["experiment"]["arms"]["without_lessons"]["reviews"], 1)

    def test_followup_result_updates_review_score(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = lab.record_cycle({"name": "target_clock_offset", "status": "pass"}, "Lag of 4 s over 20 s.",
                                     {"inputs": {"target_lag_s": 4, "duration_s": 20}}, manual=True)
            review, _ = self.review(lab, check, {"note": "At 4 s lag.", "lesson": "Check zero lag.", "next_check": "A"})
            self.assertTrue(review["score"]["runnable"])
            with patch("lab.read_health", return_value=QUIET):
                code, run = lab.run_followup(review["id"])
            self.assertEqual(code, 200, run)
            self.assertTrue(lab.learning.recent_reviews()[0]["score"]["followup_passed"])

    def test_near_duplicate_lesson_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Offset.", {}, manual=True)
            draft = {"note": "n", "lesson": BOILERPLATE, "next_check": "x"}
            first, _ = self.review(lab, check, draft)
            second, _ = self.review(lab, check, draft)
            self.assertEqual(lab.learning.approve("now", first["id"], BOILERPLATE)[0], 200)
            code, result = lab.learning.approve("now", second["id"], BOILERPLATE + " too")
            self.assertEqual(code, 409, result)
            self.assertEqual(lab.learning.approve("now", second["id"], "Report the clock height uncertainty.")[0], 200)


class CalculationCacheTests(unittest.TestCase):
    def run_cycle(self, lab, **patches):
        with ExitStack() as stack:
            for context in (*no_search(), patch("lab.read_health", return_value=QUIET),
                            patch("lab.read_gpu_temperature", return_value=55),
                            *[patch(k, **v) for k, v in patches.items()]):
                stack.enter_context(context)
            lab._cycle()

    def test_identical_scheduled_inputs_reuse_the_saved_result(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            self.run_cycle(lab)
            first = lab.snapshot()["tests"][0]
            lab.cycles = 2 * len(TOPICS)  # Same topic and same case as cycle 0.
            self.run_cycle(lab, **{"experiments.run_experiment": {"side_effect": AssertionError("sandbox ran")}})
            second = lab.snapshot()["tests"][0]
            self.assertEqual(second["cached_from"], first["id"])
            self.assertEqual(second["status"], "pass")
            self.assertTrue(second["verification"]["passed"])
            self.assertEqual(second["data"], first["data"])

    def test_changed_calculator_code_runs_the_sandbox_again(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            self.run_cycle(lab)
            lab.cycles = 2 * len(TOPICS)
            with patch("lab.calculator_digest", return_value="edited"):
                self.run_cycle(lab)
            self.assertNotIn("cached_from", lab.snapshot()["tests"][0])


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from lab import Lab


DRAFT = json.dumps({
    "note": "The prediction assumes constant gravity.",
    "lesson": "Include the surface-gravity assumption when interpreting clock offsets.",
    "next_check": "Repeat with a negative height difference.",
})


def seed_check(lab, tool="gravity_clock"):
    return lab.record_cycle({"name": tool, "status": "pass"}, "The model predicts a positive clock offset.", {}, manual=True)


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("lab.read_gpu_temperature", return_value=55))

    def test_model_selected_control_is_saved_and_runs_in_sandbox(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = lab.record_cycle(
                {"name": "target_clock_offset", "status": "pass"}, "Four seconds of lag over twenty seconds.",
                {"inputs": {"target_lag_s": 4, "duration_s": 20}, "sources": [
                    {"year": 2024, "title": "Recent clock paper", "abstract": "Control runs measure zero lag at rest."},
                    {"year": 2001, "title": "Earlier clock paper", "abstract": "The model predicts a lag during motion."},
                ]}, manual=True,
            )
            with (patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                  patch("learning.model_status", return_value={"available": True}),
                  patch("learning.run_model", return_value=json.dumps({**json.loads(DRAFT), "next_check": "A"})) as model):
                code, result = lab.review_check(check, "Test the zero-lag boundary.")
                self.assertEqual(code, 200, result)
                self.assertIn("target_lag_s", model.call_args.args[0])
                review = result["review"]
                self.assertEqual([source["year"] for source in review["source_pair"]], [2001, 2024])
                self.assertIn("Control runs measure zero lag at rest.", model.call_args.args[0])
                self.assertEqual(review["followup"]["args"], {"target_lag_s": 0, "duration_s": 20})
                code, run = lab.run_followup(review["id"])
                self.assertEqual(code, 200, run)
                self.assertTrue(run["check"]["verification"]["passed"])
                self.assertEqual(run["check"]["data"]["speed_fraction"], 0)

    def test_hot_or_unavailable_gpu_blocks_review_before_inference(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = seed_check(lab)
            for temperature in (None, 90):
                with self.subTest(temperature=temperature):
                    with (patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                          patch("lab.read_gpu_temperature", return_value=temperature),
                          patch("learning.model_status", return_value={"available": True}),
                          patch("learning.run_model") as model):
                        code, result = lab.review_check(check, "")
                    self.assertEqual(code, 409, result)
                    self.assertIn("GPU" if temperature is None else "cooling down", result["message"])
                    model.assert_not_called()
            self.assertEqual(lab.learning.recent_reviews(), [])

    def test_review_stops_if_gpu_reaches_cutoff_and_does_not_save_output(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = seed_check(lab)
            with (patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                  patch("lab.read_gpu_temperature", side_effect=[70, 90]),
                  patch("lab.time.monotonic", return_value=10) as clock,
                  patch("learning.model_status", return_value={"available": True})):
                def run_model(prompt, should_stop):
                    self.assertFalse(should_stop())
                    clock.return_value = 11
                    self.assertTrue(should_stop())
                    return DRAFT

                with patch("learning.run_model", side_effect=run_model):
                    code, result = lab.review_check(check, "")
            self.assertEqual(code, 409, result)
            self.assertIn("90", result["message"])
            self.assertEqual(lab.learning.recent_reviews(), [])

    def test_completed_review_checks_temperature_before_saving(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = seed_check(lab)
            with (patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                  patch("lab.read_gpu_temperature", side_effect=[70, 90]),
                  patch("lab.time.monotonic", return_value=10),
                  patch("learning.model_status", return_value={"available": True}),
                  patch("learning.run_model", return_value=DRAFT)):
                code, result = lab.review_check(check, "")
            self.assertEqual(code, 409, result)
            self.assertIn("90", result["message"])
            self.assertEqual(lab.learning.recent_reviews(), [])

    def test_only_approved_relevant_lessons_survive_restart_and_get_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with closing(Lab(root)) as lab:
                lab.action("pause")
                check_id = seed_check(lab)
                other_id = seed_check(lab, "velocity_clock")
                with (patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                      patch("lab.REVIEW_COOLDOWN", 0),
                      patch("learning.model_status", return_value={"available": True}),
                      patch("learning.run_model", return_value=DRAFT)):
                    code, result = lab.review_check(check_id, "Check the sign")
                    self.assertEqual(code, 200, result)
                    self.assertEqual(result["review"]["used_lessons"], [])
                    review_id = result["review"]["id"]
                    self.assertEqual(lab.learning.active_for("gravity_clock"), [])
                    code, saved = lab.update_lesson({"action": "approve", "review_id": review_id,
                                                     "text": "Always compare against the zero-height control."})
                    self.assertEqual(code, 200, saved)
                    lesson_id = saved["lesson"]["id"]
            with closing(Lab(root)) as lab:
                self.assertEqual(lab.snapshot()["mode"], "paused")
                with (patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                      patch("lab.REVIEW_COOLDOWN", 0),
                      patch("learning.choose_arm", return_value="with_lessons"),
                      patch("learning.model_status", return_value={"available": True}),
                      patch("learning.run_model", return_value=DRAFT) as model):
                    code, result = lab.review_check(other_id, "")
                    self.assertEqual(code, 200, result)
                    self.assertEqual(result["review"]["used_lessons"], [])
                    code, result = lab.review_check(check_id, "")
                    self.assertEqual(code, 200, result)
                    self.assertEqual(result["review"]["used_lessons"], [lesson_id])
                    self.assertIn("zero-height control", model.call_args.args[0])
                    self.assertEqual(lab.learning.active_for("gravity_clock")[0]["uses"], 1)
                    self.assertEqual(lab.update_lesson({"action": "archive", "id": lesson_id})[0], 200)
                    self.assertEqual(lab.learning.active_for("gravity_clock"), [])
                self.assertEqual(lab.snapshot()["stats"]["cycles"], 0)

    def test_busy_cpu_blocks_inference_without_saving_a_review(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check_id = seed_check(lab)
            with (patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 78}),
                  patch("learning.model_status", return_value={"available": True}),
                  patch("learning.run_model", side_effect=AssertionError("Inference started on a busy CPU"))):
                code, _ = lab.review_check(check_id, "")
            self.assertEqual(code, 409)
            self.assertEqual(lab.learning.recent_reviews(), [])

    def test_invalid_reply_and_failed_check_do_not_create_lessons(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check_id = seed_check(lab)
            failed = lab.record_cycle({"name": "gravity_clock", "status": "fail"}, "Calculation timed out.", {}, manual=True)
            with (patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                  patch("learning.model_status", return_value={"available": True}),
                  patch("learning.run_model", return_value="This is not a review.")):
                self.assertEqual(lab.review_check(failed, "")[0], 422)
                self.assertEqual(lab.review_check(check_id, "")[0], 422)
            self.assertEqual(lab.update_lesson({"action": "approve", "review_id": 1, "text": "Some advice."})[0], 404)
            self.assertEqual(lab.learning.recent_reviews(), [])

    def test_review_cooldown_and_lesson_links_are_durable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with closing(Lab(root)) as lab:
                check = seed_check(lab)
                with (patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                      patch("learning.model_status", return_value={"available": True}),
                      patch("learning.run_model", return_value=DRAFT)):
                    code, result = lab.review_check(check, "")
                self.assertEqual(code, 200)
                review_id = result["review"]["id"]
                code, saved = lab.update_lesson({"action": "approve", "review_id": review_id, "text": "Check limiting cases."})
                self.assertEqual(code, 200)
                lesson_id = saved["lesson"]["id"]
                lab.update_lesson({"action": "archive", "id": lesson_id})
            with closing(Lab(root)) as reopened:
                self.assertEqual(reopened.review_check(check, "")[0], 409)
                self.assertEqual(reopened.learning.recent_reviews()[0]["lesson_id"], lesson_id)


if __name__ == "__main__":
    unittest.main()

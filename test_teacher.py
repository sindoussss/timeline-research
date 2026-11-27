import io
import json
import tempfile
import time
import unittest
from contextlib import closing
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import teacher
from lab import Lab
from test_research import JOURNAL, LEDGER, QUIET, WORMHOLE, store

KEY_A, KEY_B = "gsk_" + "a" * 40, "gsk_" + "b" * 40
TEACHER_LEDGER = {"verdict": "disagree", "mechanism": "traversable wormhole", "requires": "negative energy",
                  "blocker": "limits on negative energy", "stance": "accepts the obstacle",
                  "reason": "The abstract says the energy bound still applies."}


def groq_reply(content):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(content)}}]}).encode())


def rate_limited(url="https://api.groq.com/openai/v1/chat/completions"):
    headers = Message()
    headers["retry-after"] = "120"
    return HTTPError(url, 429, "Too Many Requests", headers, io.BytesIO(b"{}"))


def lab_with_keys(directory, *keys):
    if keys:
        (Path(directory) / "groq-key.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    return Lab(Path(directory))


def classify(lab):
    store(lab, WORMHOLE)
    lab.research.save_entry("2999-01-01T00:00:00+00:00", json.loads(JOURNAL), {}, 0)
    with patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55), \
            patch("learning.model_status", return_value={"available": True}), \
            patch("research.run_model", return_value=LEDGER):
        lab._research_gpu_job()


class TeacherTests(unittest.TestCase):
    def test_without_a_key_nothing_is_sent(self):
        with tempfile.TemporaryDirectory() as directory, closing(lab_with_keys(directory)) as lab:
            self.assertFalse(lab.teacher.due())
            self.assertIn("groq-key.txt", lab.snapshot()["teacher"]["status"])

    def test_disagreement_is_saved_exported_and_taught_back(self):
        with tempfile.TemporaryDirectory() as directory, closing(lab_with_keys(directory, KEY_A)) as lab:
            classify(lab)
            with patch("teacher.call_groq", return_value=json.dumps(TEACHER_LEDGER)) as call:
                message = lab.teacher.step("2026-11-25T00:00:00+00:00")
            self.assertIn("disagrees", message)
            self.assertIn(WORMHOLE["abstract"], call.call_args.args[2])
            self.assertEqual(call.call_args.args[0], KEY_A)
            summary = lab.snapshot()["teacher"]
            self.assertEqual(summary["agreement"]["ledger"], {"checks": 1, "agree_rate": 0.0})
            examples = lab.teacher.ledger_examples()
            self.assertEqual(examples[0]["answer"]["stance"], "accepts the obstacle")
            from research import ledger_prompt
            self.assertIn("Corrected examples", ledger_prompt(WORMHOLE, examples))
            record = json.loads((Path(directory) / "teacher-examples.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["teacher"]["verdict"], "disagree")
            self.assertFalse(lab.teacher.due())  # Next check waits 15 minutes.
            row = lab.snapshot()["research"]["ledger"]["recent"][0]
            self.assertEqual((row["stance"], row["corrected_by"]), ("accepts the obstacle", teacher.DEFAULT_MODEL))
            self.assertEqual(json.loads(row["qwen_answer"])["stance"], "claims to avoid the obstacle")
            self.assertEqual(lab.snapshot()["research"]["ledger"]["worth_reading"], [])

    def test_rate_limited_first_key_falls_back_to_second(self):
        with tempfile.TemporaryDirectory() as directory, closing(lab_with_keys(directory, KEY_A, KEY_B)) as lab:
            classify(lab)
            used = []

            def opener_open(request, timeout):
                key = request.headers["Authorization"].removeprefix("Bearer ")
                used.append(key)
                if key == KEY_A:
                    raise rate_limited()
                return groq_reply(TEACHER_LEDGER)

            with patch("teacher.build_opener") as build:
                build.return_value.open.side_effect = opener_open
                message = lab.teacher.step("2026-11-25T00:00:00+00:00")
            self.assertEqual(used, [KEY_A, KEY_B])
            self.assertIn("disagrees", message)
            self.assertIn("key 2 of 2", lab.teacher.status)

    def test_all_keys_limited_backs_off(self):
        with tempfile.TemporaryDirectory() as directory, closing(lab_with_keys(directory, KEY_A, KEY_B)) as lab:
            classify(lab)
            with patch("teacher.build_opener") as build:
                build.return_value.open.side_effect = lambda request, timeout: (_ for _ in ()).throw(rate_limited())
                message = lab.teacher.step("2026-11-25T00:00:00+00:00")
            self.assertIn("All Groq keys are resting", message)
            self.assertGreater(lab.teacher.after, time.time() + 60)

    def test_journal_check_feeds_advice_into_next_entry(self):
        with tempfile.TemporaryDirectory() as directory, closing(lab_with_keys(directory, KEY_A)) as lab:
            lab.research.save_entry("2026-01-01T00:00:00+00:00", json.loads(JOURNAL), {"cycles_completed": 1}, 1)
            verdict = {"verdict": "disagree", "physics_errors": "The interval sign convention is reversed.",
                       "idea_assessment": "Inconsistent with averaged null energy bounds.",
                       "advice": "State the metric signature before quoting intervals."}
            with patch("teacher.call_groq", return_value=json.dumps(verdict)):
                lab.teacher.step("2026-11-25T00:00:00+00:00")
            lab.journal_cloud_retry_at = float("inf")  # Use the Qwen backup writer.
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval 0.5625 s^2.", {}, manual=True)
            with patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", return_value=JOURNAL) as run:
                self.assertTrue(lab._research_gpu_job())
            self.assertIn("metric signature", run.call_args.args[0])
            self.assertIn("Teacher's advice", lab.journal_path.read_text(encoding="utf-8"))

    def test_bad_teacher_output_is_rejected(self):
        with self.assertRaises(teacher.TeacherError):
            teacher.parse_ledger(json.dumps({**TEACHER_LEDGER, "mechanism": "magic"}))
        with self.assertRaises(teacher.TeacherError):
            teacher.parse_journal("not json")


if __name__ == "__main__":
    unittest.main()

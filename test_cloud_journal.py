import json
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from lab import Lab
from teacher import TeacherError
from test_research import JOURNAL, QUIET


def make(directory):
    (Path(directory) / "groq-key.txt").write_text("gsk_" + "a" * 40, encoding="utf-8")
    lab = Lab(Path(directory))
    lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
    return lab


class CloudJournalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("lab.read_gpu_temperature", return_value=55))
        self.enterContext(patch("lab.read_health", return_value=QUIET))

    def test_groq_writes_the_entry_clips_long_text_and_runs_the_idea_check(self):
        long = {**json.loads(JOURNAL), "learned": "word " * 200}
        with tempfile.TemporaryDirectory() as directory, closing(make(directory)) as lab, \
                patch("teacher.call_groq", return_value=json.dumps(long)) as call, \
                patch("research.run_model", side_effect=AssertionError("Qwen ran")), \
                patch("learning.model_status", return_value={"available": True}):
            self.assertTrue(lab._journal_step())
            entry = lab.research.last_entry()
            self.assertEqual(entry["context"]["written_by"], lab.teacher.model)
            self.assertLessEqual(len(entry["entry"]["learned"]), 320)
            self.assertEqual(entry["idea_result"]["tool"], "wormhole_qei")
            self.assertNotIn("maxLength", json.dumps(call.call_args.args[3]))
            # The idea check is news, so Groq writes the next entry at once; it does not wait an hour.
            self.assertTrue(lab._journal_step())
            self.assertEqual(len(lab.research.entries(10)), 2)
            self.assertFalse(lab._research_gpu_job())

    def test_qwen_takes_over_when_groq_fails(self):
        with tempfile.TemporaryDirectory() as directory, closing(make(directory)) as lab, \
                patch("learning.model_status", return_value={"available": True}):
            with patch("teacher.call_groq", side_effect=TeacherError("Groq could not be reached.")):
                self.assertTrue(lab._journal_step())
            self.assertGreater(lab.journal_cloud_retry_at, time.time())
            with patch("research.run_model", return_value=JOURNAL):
                self.assertTrue(lab._research_gpu_job())
            self.assertIsNotNone(lab.research.last_entry())


if __name__ == "__main__":
    unittest.main()

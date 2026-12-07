"""OpenRouter does the small jobs first; the local Qwen takes over when it cannot."""
import json
import tempfile
import time
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import openrouter
import research
from lab import Lab, timestamp
from test_research import JOURNAL, QUIET, WORMHOLE, store

KEY = "sk-or-v1-" + "a" * 40
REPLY = json.dumps({"choices": [{"message": {"content": "```json\n{\"ok\": true}\n```"}}]}).encode()


def with_key(directory):
    (Path(directory) / "openrouter-key.txt").write_text(KEY, encoding="utf-8")
    return Lab(Path(directory))


def refusal(code):
    return HTTPError("https://openrouter.ai", code, "no", {}, BytesIO(b""))


class ClientTests(unittest.TestCase):
    def test_counts_requests_and_keeps_some_for_the_journal(self):
        with tempfile.TemporaryDirectory() as directory, closing(with_key(directory)) as lab, \
                patch("openrouter.MIN_GAP", 0):
            client = lab.openrouter
            with patch.object(client, "_post", return_value=REPLY):
                self.assertEqual(json.loads(client.call("hi", {"type": "object"})), {"ok": True})
            self.assertEqual(client.used_today(), 1)
            lab._write(openrouter_day={"day": time.strftime("%Y-%m-%d", time.gmtime()),
                                       "count": openrouter.DAILY_LIMIT - openrouter.JOURNAL_RESERVE})
            self.assertFalse(client.available())                 # Ordinary jobs stop here ...
            self.assertTrue(client.available(journal=True))      # ... the journal may still use the reserve.

    def test_a_used_up_allowance_pauses_until_midnight_and_a_hiccup_briefly(self):
        with tempfile.TemporaryDirectory() as directory, closing(with_key(directory)) as lab, \
                patch("openrouter.MIN_GAP", 0):
            client = lab.openrouter
            with patch.object(client, "_post", side_effect=refusal(429)), \
                    self.assertRaises(openrouter.OpenRouterError):
                client.call("hi", {})
            self.assertLess(client.blocked_until, time.time() + openrouter.ERROR_BACKOFF + 5)
            client.blocked_until = 0
            with patch.object(client, "_post", side_effect=refusal(402)), \
                    self.assertRaises(openrouter.OpenRouterError):
                client.call("hi", {})
            self.assertEqual(client.blocked_until, openrouter.next_midnight_utc())
            self.assertNotIn(KEY, client.status)

    def test_no_key_means_off(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            self.assertFalse(lab.openrouter.available())
            self.assertFalse(lab.openrouter.summary()["enabled"])


class FallbackTests(unittest.TestCase):
    def test_openrouter_classifies_a_paper_and_qwen_takes_over_when_it_fails(self):
        with tempfile.TemporaryDirectory() as directory, closing(with_key(directory)) as lab, \
                patch("openrouter.MIN_GAP", 0):
            store(lab, WORMHOLE)
            answer = {"mechanism": research.MECHANISMS[0], "requires": "negative energy",
                      "blocker": research.BLOCKERS[0], "stance": research.STANCES[1]}
            good = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode()
            with patch.object(lab.openrouter, "_post", return_value=good), \
                    patch.object(lab, "_journal_context_if_due", return_value=None), \
                    patch.object(lab, "_gpu_job", side_effect=AssertionError("Qwen should not run")):
                self.assertTrue(lab._research_gpu_job())
            self.assertTrue(any("Ledger (" in event["text"] for event in lab.snapshot()["events"]))

            store(lab, {**WORMHOLE, "id": "doi:10.1/other", "title": "Another traversable wormhole"})
            lab.openrouter.blocked_until = 0
            with patch.object(lab.openrouter, "_post", side_effect=refusal(429)), \
                    patch.object(lab, "_journal_context_if_due", return_value=None), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch.object(lab, "_gpu_job", return_value=(409, {"message": "busy"})) as gpu:
                self.assertTrue(lab._research_gpu_job())
            gpu.assert_called_once()                              # Qwen took the job.
            lab.reviewing = False                                 # The mocked GPU job never released its claim.
            lab.review_finished.set()

    def test_backup_journal_uses_openrouter(self):
        with tempfile.TemporaryDirectory() as directory, closing(with_key(directory)) as lab, \
                patch("openrouter.MIN_GAP", 0):
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
            lab.health = dict(QUIET)
            entry = {**json.loads(JOURNAL), "idea": "none", "idea_check": "none", "nogo_verdict": "unclear"}
            reply = json.dumps({"choices": [{"message": {"content": json.dumps(entry)}}]}).encode()
            with patch.object(lab.openrouter, "_post", return_value=reply):
                self.assertTrue(lab._cloud_research_job())
            self.assertEqual(lab.research.last_entry()["context"]["written_by"], lab.openrouter.model)

    def test_online_writers_continue_without_the_hourly_wait_but_qwen_keeps_it(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
            lab.research.save_entry(timestamp(), json.loads(JOURNAL), {}, 1)
            self.assertIsNone(lab._journal_context_if_due(research.CLOUD_JOURNAL_GAP))   # Nothing new yet.
            time.sleep(1.1)
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
            self.assertIsNotNone(lab._journal_context_if_due(research.CLOUD_JOURNAL_GAP))
            self.assertIsNone(lab._journal_context_if_due())                              # Qwen waits an hour.


if __name__ == "__main__":
    unittest.main()

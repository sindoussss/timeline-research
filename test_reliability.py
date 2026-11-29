import json
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import research
from lab import GPU_FAILURES_BEFORE_SKIP, Lab, idea_verdict
from test_research import JOURNAL, QUIET, WORMHOLE, store


class KeepAwakeTests(unittest.TestCase):
    def test_awake_only_while_research_can_run(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab, \
                patch("lab.set_keep_awake", return_value=True) as awake:
            lab.health = dict(QUIET)
            lab._update_awake()
            self.assertTrue(lab.keep_awake)
            awake.assert_called_with(True)
            for change in ({"paused": True}, {"health": {**QUIET, "ac_power": False}}, {"cpu_cool_until": time.time() + 60}):
                with self.subTest(change=change):
                    lab.paused, lab.health, lab.cpu_cool_until = False, dict(QUIET), 0
                    lab._update_awake()
                    for key, value in change.items():
                        setattr(lab, key, value)
                    lab._update_awake()
                    self.assertFalse(lab.keep_awake)
                    awake.assert_called_with(False)


class WorkerErrorTests(unittest.TestCase):
    def test_an_error_in_one_tick_does_not_stop_the_research_thread(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab, \
                patch("lab.set_keep_awake", return_value=True), patch("lab.WORKER_ERROR_PAUSE", 0):
            ticks = []

            def tick():
                ticks.append(1)
                if len(ticks) == 1:
                    raise KeyError("missing_field")
                lab.stop.set()        # The second tick ran: the thread survived the error.
                return False

            with patch.object(lab, "_tick", side_effect=tick):
                lab._loop()
            self.assertEqual(len(ticks), 2)
            self.assertTrue(any("worker hit an error" in event["text"] and "KeyError" in event["text"]
                                for event in lab.snapshot()["events"]))
            self.assertIn("missing_field", (Path(directory) / "worker-errors.log").read_text(encoding="utf-8"))


class BackoffTests(unittest.TestCase):
    def test_repeatedly_failing_journal_is_skipped_so_the_map_runs(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            store(lab, WORMHOLE)
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
            with patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", side_effect=RuntimeError("Qwen returned an invalid review.")):
                for _ in range(GPU_FAILURES_BEFORE_SKIP):
                    lab.review_after = lab.review_retry_at = 0
                    lab._research_gpu_job()
            self.assertGreater(lab.gpu_skip_until["journal"], time.time())
            self.assertTrue(any("skipped" in item["text"] for item in lab.health_report()))
            ledger = json.dumps({"mechanism": "traversable wormhole", "requires": "negative energy",
                                 "blocker": "limits on negative energy", "stance": "unclear"})
            with patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", return_value=ledger) as run:
                lab.review_after = lab.review_retry_at = 0
                self.assertTrue(lab._research_gpu_job())
                self.assertEqual(run.call_args.args[2], research.LEDGER_SCHEMA)  # The map got the slot.
            self.assertEqual(lab.research.proposal_map()["classified"], 1)


class HealthReportTests(unittest.TestCase):
    def test_normal_paused_and_stale_states(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.health = dict(QUIET)
            lab.event("system", "started")
            self.assertEqual(lab.health_report()[0]["level"], "ok")
            with lab.db:
                lab.db.execute("UPDATE events SET at='2000-01-01T00:00:00+00:00'")
            self.assertTrue(any("No activity" in item["text"] for item in lab.health_report()))
            lab.action("pause")
            report = lab.health_report()
            self.assertTrue(any("Paused" in item["text"] for item in report))
            self.assertIn("lab_health", lab.snapshot())

    def test_gpu_warning_counts_real_failures_not_words(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.health = dict(QUIET)
            for _ in range(3):        # Ordinary messages that happen to say "could not" or "failed".
                lab.event("guard", "The quick checks found 1 mistake(s), but Groq could not fix them.")
                lab.event("review", "Check and fix: a units check failed and the writer fixed it.")
            self.assertFalse(any("GPU jobs failed" in item["text"] for item in lab.health_report()))
            lab.gpu_failure_times = [time.time()] * 3
            self.assertTrue(any("3 GPU jobs failed" in item["text"] for item in lab.health_report()))
            lab.gpu_failure_times = [time.time() - 7200] * 3          # Older than an hour: no longer counted.
            self.assertFalse(any("GPU jobs failed" in item["text"] for item in lab.health_report()))


class IdeaVerdictTests(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(idea_verdict("wormhole_qei", {"allowed": False}), "ruled out")
        self.assertEqual(idea_verdict("casimir_throat", {"feasible": True}), "passes")
        self.assertEqual(idea_verdict("ctc_qubit", {"classical_consistent": False}), "quantum-only")

    def test_journal_idea_check_records_a_verdict(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
            with patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", return_value=JOURNAL):
                lab._research_gpu_job()
            self.assertEqual(lab.research.last_entry()["idea_result"]["verdict"], "ruled out")

    def test_ledger_prompt_explains_the_labels(self):
        prompt = research.ledger_prompt(WORMHOLE)
        self.assertIn("quantum energy inequalities or averaged null energy", prompt)


if __name__ == "__main__":
    unittest.main()

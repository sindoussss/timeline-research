import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from lab import Lab, timestamp
from test_learning import DRAFT, seed_check


class AutonomousResearchTests(unittest.TestCase):
    def test_cpu_spike_after_search_rechecks_and_finishes_same_cycle(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            with (patch("papers.search_papers", return_value=[]),
                  patch("papers.search_arxiv", return_value=[]),
                  patch("papers.search_openalex", return_value=[]), patch("papers.search_semantic_scholar", return_value=[]),
                  patch("papers.fetch_abstracts", return_value={}),
                  patch("lab.read_gpu_temperature", return_value=55),
                  patch("lab.read_health", side_effect=[
                      {"ac_power": True, "cpu_util": 51},
                      {"ac_power": True, "cpu_util": 19},
                  ]),
                  patch.object(lab.wake, "wait") as wait):
                lab._cycle()
            wait.assert_called_once_with(5)
            self.assertEqual(lab.cycles, 1)
            self.assertIsNone(lab.resource_hold)
            self.assertEqual(lab.snapshot()["tests"][0]["status"], "pass")

    def test_automatic_search_continues_during_review_delay(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = seed_check(lab)
            lab._write(pending_review=check)
            with (patch("lab.time.time", return_value=100),
                  patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                  patch("lab.read_gpu_temperature", return_value=55),
                  patch.object(lab, "_cycle") as cycle,
                  patch("learning.run_model") as model):
                lab.review_after = 110
                self.assertTrue(lab._tick())
                cycle.assert_called_once()
                model.assert_not_called()
                self.assertEqual(lab._pending_reviews(), [check])

    def test_source_archive_searches_older_records_and_pages(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            with lab.db:
                lab.db.executemany("INSERT INTO papers VALUES (?,?,?)", [
                    ("old", '{"id":"old","title":"Old clock paper","provider":"arXiv"}', 1),
                    ("new", '{"id":"new","title":"New clock paper","provider":"Crossref"}', 2),
                ])
            lab.ranked = [{"id": "new"}]
            self.assertEqual(lab.source_archive("", 1, 1)["papers"][0]["id"], "old")
            self.assertEqual(lab.source_archive("arXiv", 0, 1)["total"], 1)
            self.assertEqual(lab.source_archive("arXiv", 0, 1)["papers"][0]["id"], "old")

    def test_run_request_starts_a_search_while_review_is_on_its_short_break(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = seed_check(lab)
            lab._write(pending_review=check)
            with (patch("lab.time.time", return_value=100),
                  patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                  patch("lab.read_gpu_temperature", return_value=55),
                  patch.object(lab, "_cycle") as cycle):
                lab.review_after = 110
                self.assertTrue(lab.action("run")[0])
                lab._tick()
                cycle.assert_called_once()
            self.assertEqual(lab._read("pending_review", None), check)

    def test_worker_rechecks_old_hold_against_current_cutoff(self):
        for trip, current, clears in ((70, 58, True), (70, 90, False), (90, 58, False), (None, 58, False)):
            with self.subTest(trip=trip, current=current), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with closing(Lab(root)) as lab, patch("lab.time.time", return_value=100):
                    lab._write(thermal_until=3700)
                    if trip is not None:
                        lab.event("guard", f"GPU reached {trip} °C. Research will rest for at least one hour.")
                with (closing(Lab(root)) as lab, patch("lab.time.time", return_value=110),
                      patch("lab.read_health", return_value={"ac_power": True, "cpu_util": 8}),
                      patch("lab.read_gpu_temperature", return_value=current),
                      patch.object(lab, "_cycle") as cycle):
                    lab._tick()
                    if clears:
                        self.assertEqual(lab.thermal_until, 0)
                        cycle.assert_called_once()
                    else:
                        expected = 3710 if trip == 70 else 3700
                        self.assertEqual(lab.snapshot()["thermal"]["hold_until"], timestamp(expected))
                        cycle.assert_not_called()

    def test_gpu_can_start_below_cutoff_without_a_thermal_hold(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            for temperature in (70, 89):
                with patch("lab.read_gpu_temperature", return_value=temperature):
                    self.assertIsNone(lab._thermal_gate())

    def test_old_scan_timer_is_removed_without_touching_the_thermal_hold(self):
        with tempfile.TemporaryDirectory() as directory, patch("lab.time.time", return_value=100):
            with closing(Lab(Path(directory))) as lab:
                lab._write(cycles=1, next_run=390, thermal_until=3700)
                with lab.db:
                    lab.db.execute("DELETE FROM settings WHERE key='continuous_scans'")
            with closing(Lab(Path(directory))) as lab:
                self.assertLessEqual(lab.next_run, 100)
                self.assertEqual(lab.thermal_until, 3700)

    def test_completed_cycle_makes_next_search_due_immediately(self):
        with tempfile.TemporaryDirectory() as directory, patch("lab.time.time", return_value=100):
            with closing(Lab(Path(directory))) as lab:
                lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Control passed.", {})
                self.assertEqual(lab.next_run, 100)

    def test_hour_hold_survives_restart_and_waits_for_cool_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            with closing(Lab(Path(directory))) as lab, patch("lab.time.time", return_value=100):
                with patch("lab.read_gpu_temperature", return_value=90):
                    self.assertIsNotNone(lab._thermal_gate())
                self.assertEqual(lab.thermal_until, 3700)
                self.assertFalse(lab.action("run")[0])
                self.assertEqual(lab.manual_check("gravity_clock", {})[0], 409)
            with closing(Lab(Path(directory))) as lab, patch("lab.time.time", return_value=3699) as now:
                with patch("lab.read_gpu_temperature") as read:
                    self.assertIsNotNone(lab._thermal_gate())
                    read.assert_not_called()
                now.return_value = 3700
                for temperature in (90, 75, None):
                    with patch("lab.read_gpu_temperature", return_value=temperature):
                        self.assertIsNotNone(lab._thermal_gate())
                    self.assertEqual(lab.thermal_until, 3700)
                with patch("lab.read_gpu_temperature", return_value=74):
                    self.assertIsNone(lab._thermal_gate())
                self.assertEqual(lab.thermal_until, 0)

    def test_worker_reviews_pending_check_once_without_approving_a_lesson(self):
        health = {"ac_power": True, "cpu_util": 8}
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = seed_check(lab)
            lab._write(pending_review=check)
            with (patch("lab.read_health", return_value=health),
                  patch("lab.read_gpu_temperature", return_value=55),
                  patch("learning.model_status", return_value={"available": True}),
                  patch("learning.run_model", return_value=DRAFT) as model):
                lab._tick()
                self.assertEqual(lab.learning.recent_reviews()[0]["check_id"], check)
                self.assertEqual(lab.learning.recent_lessons(), [])
                model.assert_called_once()
                self.assertEqual(lab._pending_reviews(), [])

    def test_worker_automatically_resumes_after_hour_and_cool_reading(self):
        health = {"ac_power": True, "cpu_util": 8}
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            with (patch("lab.read_health", return_value=health),
                  patch("lab.time.time", return_value=100) as now,
                  patch("lab.read_gpu_temperature", return_value=90) as gpu,
                  patch.object(lab, "_cycle") as cycle):
                lab._tick()
                gpu.return_value = 55
                now.return_value = 3699
                lab._tick()
                cycle.assert_not_called()
                now.return_value = 3700
                gpu.return_value = 75
                lab._tick()
                cycle.assert_not_called()
                gpu.return_value = 74
                lab._tick()
                cycle.assert_called_once()

    def test_reference_check_rejects_incorrect_solver_output(self):
        from workflow import verify_case

        inputs = {"target_lag_s": 4, "duration_s": 20}
        result = {"status": "pass", "data": {"speed_fraction": 0.61}}
        self.assertFalse(verify_case("target_clock_offset", inputs, result)["passed"])
        result["data"]["speed_fraction"] = 0.6
        self.assertTrue(verify_case("target_clock_offset", inputs, result)["passed"])

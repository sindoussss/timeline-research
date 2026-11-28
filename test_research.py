import json
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import papers
import research
from lab import Lab, guard_reason


QUIET = {"ac_power": True, "cpu_util": 8, "cpu_limit": 100}
WORMHOLE = {"id": "doi:10.1/worm", "title": "A traversable wormhole without exotic matter",
            "abstract": "We argue that a traversable wormhole can avoid quantum energy inequalities.",
            "year": 2025, "url": "https://doi.org/10.1/worm"}
CLOCK = {"id": "doi:10.1/clock", "title": "Optical clocks", "abstract": "Clock comparison at two heights.", "year": 2020}
LEDGER = json.dumps({"mechanism": "traversable wormhole", "requires": "negative energy density",
                     "blocker": "limits on negative energy", "stance": "claims to avoid the obstacle"})
JOURNAL = json.dumps({
    "learned": "Light-cone intervals stay spacelike before the light arrival boundary: s^2 = m(m+2).",
    "open_question": "Can any wormhole model satisfy energy inequalities?", "next_plan": "Search for QEI-compatible wormholes.",
    "next_search": "wormhole quantum energy inequality bounds", "idea": "A slowly rotating throat might spread negative energy.",
    "idea_test": "Compute the averaged null energy along the throat.", "previous_idea_verdict": "no previous idea",
    "idea_check": "wormhole_qei", "idea_value": 1,
    "idea_formula": "tau = (3*hbar*G*b**2/(4*pi*c**7))**(1/4)",
    "idea_derivation": "rho = c**4/(8*pi*G*b**2); tau = (3*hbar*G*b**2/(4*pi*c**7))**(1/4)",
    "idea_limit": "b -> 0: tau = 0",
})


def store(lab, *items):
    with lab.db:
        for paper in items:
            lab.db.execute("INSERT INTO papers VALUES (?,?,?)", (paper["id"], json.dumps(paper), time.time()))


class CpuHeatTests(unittest.TestCase):
    def test_sustained_slowdown_holds_then_resumes_after_recovery(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            hot = {**QUIET, "cpu_limit": 60}
            with patch("lab.read_health", side_effect=lambda: dict(hot)):
                self.assertIsNone(guard_reason(lab._sample()))  # One dip is not enough.
                lab._sample()
                self.assertIn("cooling", guard_reason(lab._sample()))
            self.assertTrue(lab.cpu_cool_until)
            lab.cpu_cool_until = time.time() - 1  # Cooldown elapsed but still slowed.
            with patch("lab.read_health", side_effect=lambda: dict(hot)):
                self.assertIn("recover", guard_reason(lab._sample()))
            with patch("lab.read_health", side_effect=lambda: dict(QUIET)):
                self.assertIsNone(guard_reason(lab._sample()))
            self.assertEqual(lab.cpu_cool_until, 0)

    def test_hold_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            with closing(Lab(Path(directory))) as lab:
                lab.cpu_cool_until = time.time() + 600
                lab._write(cpu_cool_until=lab.cpu_cool_until)
            with closing(Lab(Path(directory))) as lab, patch("lab.read_health", return_value=dict(QUIET)):
                self.assertIn("cooling", guard_reason(lab._sample()))


class OpenAlexTests(unittest.TestCase):
    def tearDown(self):
        papers._openalex_block.update(until=0.0, reason="")

    def test_budget_error_stops_requests_until_reset(self):
        papers._block_openalex(429, False)
        self.assertFalse(papers.openalex_status()["available"])
        self.assertIn("openalex-key.txt", papers.openalex_status()["detail"])
        with patch("papers._metadata_json", side_effect=AssertionError("called")):
            self.assertEqual(papers.search_openalex("wormholes"), [])

    def test_key_file_is_loaded(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("OPENALEX_API_KEY", None)
            (Path(directory) / "openalex-key.txt").write_text("abcDEF123456\n", encoding="utf-8")
            with closing(Lab(Path(directory))):
                self.assertEqual(os.environ["OPENALEX_API_KEY"], "abcDEF123456")


class LedgerAndJournalTests(unittest.TestCase):
    def test_ledger_classifies_only_time_travel_papers_and_flags_workarounds(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            store(lab, CLOCK, WORMHOLE)
            lab.research.save_entry("2999-01-01T00:00:00+00:00", json.loads(JOURNAL), {}, 0)  # No journal due.
            with patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", return_value=LEDGER) as run:
                self.assertTrue(lab._research_gpu_job())
                self.assertIn("traversable wormhole", run.call_args.args[0])
                self.assertEqual(run.call_args.args[2], research.LEDGER_SCHEMA)
            ledger = lab.snapshot()["research"]["ledger"]
            self.assertEqual(ledger["classified"], 1)
            self.assertEqual(ledger["worth_reading"][0]["paper_id"], WORMHOLE["id"])
            self.assertIsNone(lab.research.next_paper())  # The clock paper is not a proposal.
            self.assertIn("traversable wormhole quantum energy inequalities",
                          [query["text"] for query in lab.research.queries()])

    def test_bad_classification_is_not_retried_forever(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            store(lab, WORMHOLE)
            lab.research.save_entry("2999-01-01T00:00:00+00:00", json.loads(JOURNAL), {}, 0)
            with patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", return_value='{"mechanism": "magic"}'):
                lab._research_gpu_job()
            self.assertIsNone(lab.research.next_paper())
            self.assertGreater(lab.review_retry_at, time.time())

    def test_journal_is_written_from_activity_and_saved_as_markdown(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval 0.5625 s^2.", {}, manual=True)
            with patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", return_value=JOURNAL) as run:
                self.assertTrue(lab._research_gpu_job())
                self.assertIn("causality_check pass", run.call_args.args[0])
                self.assertEqual(run.call_args.args[3], 640)
            text = lab.journal_path.read_text(encoding="utf-8")
            self.assertIn("**Unverified idea.** A slowly rotating throat", text)
            # The lab ran the calculation Qwen picked and attached its result to the entry.
            result = lab.research.last_entry()["idea_result"]
            self.assertEqual((result["tool"], result["status"]), ("wormhole_qei", "pass"))
            self.assertIn("cannot stay open", result["summary"])
            self.assertIn("**Lab check of the idea (check #", text)
            check = next(t for t in lab.snapshot()["tests"] if t["id"] == result["check_id"])
            self.assertTrue(check["verification"]["passed"])
            self.assertIn("wormhole quantum energy inequality bounds", [q["text"] for q in lab.research.queries()])
            # The next entry waits for the hour and for new activity.
            lab.review_after = lab.review_retry_at = 0
            with patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", side_effect=AssertionError("journal ran again")):
                self.assertFalse(lab._research_gpu_job())

    def test_paused_lab_runs_no_research_job(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            store(lab, WORMHOLE)
            lab.action("pause")
            with patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", side_effect=AssertionError("ran while paused")):
                self.assertFalse(lab._research_gpu_job())


class PromptSizeTests(unittest.TestCase):
    def test_journal_prompt_fits_the_model_context(self):
        long = {"title": "x" * 90, "year": 2025, "mechanism": research.MECHANISMS[0], "requires": "y" * 80,
                "blocker": research.BLOCKERS[0], "stance": research.STANCES[0]}
        context = {"checks_since_last_entry": {f"tool{i} pass": i for i in range(6)}, "example_check": "z" * 300,
                   "new_proposals": [long] * 4, "approved_lessons": ["w" * 200],
                   "proposal_map": [{"mechanism": m, "papers": 9, "main_blocker": research.BLOCKERS[0],
                                     "claims_to_avoid": 1} for m in research.MECHANISMS[:-1]],
                   "previous_idea": "i" * 320, "previous_plan": "p" * 260, "cycles_completed": 999}
        self.assertLessEqual(len(research.journal_prompt(context).encode("utf-8")), research.MAX_JOURNAL_PROMPT_BYTES)


class QueryPoolTests(unittest.TestCase):
    def test_unrelated_or_long_phrases_are_rejected(self):
        self.assertIsNone(research.clean_query("best pizza in town"))
        self.assertIsNone(research.clean_query("wormhole"))
        self.assertEqual(research.clean_query("Warp drive; energy!"), "Warp drive energy")

    def test_dry_phrases_retire(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            phrase = lab.research.next_query()
            for _ in range(research.DRY_RUNS_TO_RETIRE - 1):
                self.assertFalse(lab.research.record_query(phrase, 0))
            self.assertTrue(lab.research.record_query(phrase, 0))
            self.assertNotEqual(lab.research.next_query(), phrase)

    def test_odd_cycles_search_an_exploration_phrase(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.cycles = 1
            phrase = lab.research.next_query()
            found = [{"id": "doi:10.1/new", "title": "New wormhole", "abstract": "", "year": 2025}]
            with (patch("papers.search_papers", return_value=found) as crossref,
                  patch("papers.search_arxiv", return_value=[]), patch("papers.search_openalex", return_value=[]), patch("papers.search_semantic_scholar", return_value=[]),
                  patch("papers.fetch_abstracts", return_value={}),
                  patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55)):
                lab._cycle()
            self.assertEqual(crossref.call_args.args[0], phrase)
            row = next(q for q in lab.research.queries() if q["text"] == phrase)
            self.assertEqual((row["runs"], row["new_records"]), (1, 1))


if __name__ == "__main__":
    unittest.main()

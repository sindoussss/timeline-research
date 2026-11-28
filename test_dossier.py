"""Evidence dossiers: the sweep, the chapter loop, the independent review and the documents."""
import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path

import dossier
import experiments
from lab import Lab, idea_verdict

FORD = {"kind": "article", "authors": [{"family": "Ford", "given": "L. H."}, {"family": "Roman", "given": "T. A."}],
        "year": 1996, "title": "Quantum field theory constrains traversable wormhole geometries",
        "journal": "Physical Review D", "volume": "53", "issue": "", "pages": "5496-5507",
        "doi": "10.1103/physrevd.53.5496", "verified_by": "Crossref"}
EVIDENCE = {"idea": "Orbit a black hole at four horizon radii to age slower.", "track": "future",
            "proposed_by": "the journal writer", "formula": "tau = t*sqrt(1 - 3*G*M/(r*c**2))",
            "ladder": {"step": 5, "of": 8, "status": "Worth showing a physicist."},
            "calculation": "Each year in orbit is 1.26 years far away.", "rejected_sources": 1,
            "sweep": {"tool": "black_hole_time", "input": "radius_rs", "unit": "r_s", "own_value": 4,
                      "columns": ["earth_years_per_orbit_year"],
                      "rows": [{"input": x, "verdict": "within reach" if x >= 3 else "beyond today",
                                "earth_years_per_orbit_year": (1 - 1.5 / x) ** -0.5} for x in (2, 3, 4, 8, 16)]},
            "_sources": [FORD], "_passages": [{"source": 1, "section": "II", "text": "A bound on negative energy."}]}


def chapter(n=300, cite="[1]"):
    return json.dumps({"text": ("This chapter reports what the lab found. " * (n // 7)) + f"See {cite}.\n\nAnd [7] "
                               "as the review says [judge_review].",
                       "gaps": "none"})


class SweepTests(unittest.TestCase):
    def test_inputs_cover_the_range_and_include_the_ideas_own_value(self):
        wide = {"min": 1e-36, "max": 1e26}
        values = dossier.sweep_inputs(wide, 1.0)
        self.assertIn(1.0, values)
        self.assertTrue(all(1e-36 <= v <= 1e26 for v in values))
        self.assertGreater(max(values) / min(values), 1e5)      # Logarithmic: spans orders of magnitude.
        narrow = dossier.sweep_inputs({"min": 1.5, "max": 100}, 4)
        self.assertIn(4.0, narrow)
        self.assertEqual((min(narrow), max(narrow)), (1.5, 100.0))

    def test_sweep_runs_the_real_calculator(self):
        table = dossier.sweep("black_hole_time", "radius_rs", 4, experiments.run_experiment, idea_verdict)
        self.assertGreaterEqual(len(table["rows"]), 10)
        self.assertTrue(table["columns"])
        verdicts = {row["verdict"] for row in table["rows"]}
        self.assertGreater(len(verdicts), 1)                     # The verdict changes somewhere across the range.
        self.assertIsNotNone(dossier.sweep_figure(table))


class DossierFlowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.store = dossier.Dossiers(self.db, threading.Lock(), Path(self.directory.name))

    def tearDown(self):
        self.db.close()
        self.directory.cleanup()

    def test_chapters_then_review_then_documents(self):
        self.store.request("journal", 34, "2026-11-28T00:00:00+00:00")
        self.store.start("journal", 34, 5, "future", EVIDENCE, "2026-11-28T00:00:00+00:00")
        self.assertEqual(self.store.pending(), [])               # Starting a dossier clears its request.
        prompts, steps, reviewed = [], [], []
        review = json.dumps({"verdict": "minor problems", "unsupported_claims": ["The orbit is easy to reach."],
                             "physics_errors": [], "overclaiming": [], "summary": "Mostly supported."})
        while (row := self.store.unfinished()):
            steps.append(self.store.advance(row, lambda p: prompts.append(p) or chapter(800),
                                            lambda p: reviewed.append(p) or review, "writer (Groq)", "checker (Groq)"))
        self.assertEqual(len(prompts), len(dossier.CHAPTERS))   # One call per chapter, then the review.
        self.assertGreater(len(reviewed), 1)                     # A long draft is reviewed in parts ...
        self.assertTrue(all(len(p) < 18_000 for p in reviewed))  # ... each small enough for the free tier.
        self.assertIn("independent review", steps[-2])
        self.assertIn(f"read in {len(reviewed)} parts", steps[-2])
        self.assertTrue(steps[-1].startswith("the documents"))
        self.assertIn("Do not repeat what earlier chapters said", prompts[1])
        self.assertIn('"status": "written"', prompts[1])         # Later chapters see the outline of earlier ones.
        done = self.store.list()[0]
        self.assertEqual((done["state"], done["chapters_done"]), ("done", len(dossier.CHAPTERS)))
        page = (self.store.folder / done["html"]).read_text(encoding="utf-8")
        self.assertIn("(Ford &amp; Roman, 1996)", page)          # [1] became an APA citation ...
        self.assertNotIn("[7]", page)                            # ... and a number outside the list was removed,
        self.assertNotIn("judge_review]", page)                  # ... as was a label that is not a source number.
        self.assertIn("model opinions and can be wrong", prompts[0])
        self.assertIn("Never repeat a review's number as fact", prompts[0])
        self.assertIn('"sweep": {"tool": "black_hole_time"', reviewed[0])     # The reviewer sees the computed rows ...
        self.assertIn("is not fabricating", reviewed[0])                       # ... and is told they are evidence.
        self.assertIn("The orbit is easy to reach.", page)       # The reviewer's findings are printed as given.
        self.assertIn("data:image/png;base64", page)             # The sweep figure, drawn by code.
        self.assertIn("not a proof or a discovery", page)
        self.assertTrue((self.store.folder / done["docx"]).stat().st_size > 10_000)

    def test_failures_pause_and_eventually_stop(self):
        self.store.start("scout", 3, 5, "past", EVIDENCE, "2026-11-28T00:00:00+00:00")
        for attempt in range(dossier.MAX_FAILURES):
            row = self.store.unfinished()
            with self.assertRaises(dossier.DossierError):
                self.store.advance(row, lambda p: json.dumps({"text": "Too short.", "gaps": ""}), None, "w", "r")
            self.store.failed_once(row)
        self.assertIsNone(self.store.unfinished())
        self.assertEqual(self.store.list()[0]["state"], "failed")
        self.assertFalse(self.store.has("scout", 3))             # A failed dossier can be requested again.

    def test_parsers_reject_bad_answers(self):
        with self.assertRaises(dossier.DossierError):
            dossier.parse_review(json.dumps({"verdict": "great", "summary": ""}))
        parsed = dossier.parse_chapter(chapter())
        self.assertEqual(parsed["gaps"], "none")


class LabRequestTests(unittest.TestCase):
    def test_requests_need_an_idea_on_the_ladder(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            code, result = lab.request_dossier({"source": "elsewhere", "id": 1})
            self.assertEqual(code, 400)
            self.assertIn("dossiers", lab.snapshot())


if __name__ == "__main__":
    unittest.main()

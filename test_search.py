"""Search quality: ranking, the glossary, new sources, the abstract backfill and the retrieval test."""
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import papers
import retrieval_bench
from lab import Lab


def paper(paper_id, title, abstract=""):
    return {"id": paper_id, "title": title, "abstract": abstract}


class RankingTests(unittest.TestCase):
    def test_stemming_and_accents(self):
        self.assertEqual(papers._words("Converting signalling Gödel"), ["convert", "signal", "godel"])

    def test_glossary_finds_the_long_form_of_an_abbreviation(self):
        library = [paper("10.1234/a", "Closed timelike curves in rotating spacetimes"), paper("10.1234/b", "Curves of light")]
        library += [paper(f"10.1234/x{i}", f"Unrelated paper {i}") for i in range(20)]
        self.assertEqual(papers.rank_papers("CTC", library)[0]["id"], "10.1234/a")
        self.assertIn("quantum", papers._expansions("QEI bounds"))
        self.assertEqual(papers._expansions("plain words only"), [])

    def test_a_short_title_only_record_does_not_beat_the_same_topic_with_an_abstract(self):
        library = [paper("10.1234/short", "Wormhole"),
                   paper("10.1234/full", "Traversable wormhole throats",
                         "Quantum inequalities limit how long negative energy at a wormhole throat can last.")]
        library += [paper(f"10.1234/x{i}", f"Clock paper {i}", "Atomic clocks and time.") for i in range(20)]
        self.assertEqual(papers.rank_papers("quantum inequality wormhole throat", library)[0]["id"], "10.1234/full")

    def test_the_version_with_an_abstract_fills_a_shared_title_slot(self):
        library = [paper("10.1234/a", "Gravitational redshift with GPS satellites"),
                   paper("10.1234/b", "Gravitational redshift with GPS satellites", "Clocks on eccentric orbits.")]
        ranked = papers.rank_papers("gravitational redshift GPS", library)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["abstract"], "Clocks on eccentric orbits.")


class SourceTests(unittest.TestCase):
    def test_semantic_scholar_keeps_only_papers_with_a_doi_or_arxiv_number(self):
        reply = {"data": [
            {"paperId": "abc123", "title": "Wormholes", "year": 1996, "abstract": "Bounds.", "venue": "PRD",
             "externalIds": {"DOI": "10.1103/PhysRevD.53.5496"}},
            {"paperId": "def456", "title": "Time machines", "externalIds": {"ArXiv": "gr-qc/9502001"}},
            {"paperId": "ghi789", "title": "No identifier", "externalIds": {}},
        ]}
        with patch("papers._metadata_json", return_value=reply), patch.dict(papers._semantic_scholar_block, {"until": 0}):
            found = papers.search_semantic_scholar("wormhole")
        self.assertEqual([record["id"] for record in found], ["10.1103/physrevd.53.5496", "arxiv:gr-qc/9502001"])
        self.assertEqual(found[0]["abstract"], "Bounds.")

    def test_semantic_scholar_waits_after_a_refusal(self):
        with patch.dict(papers._semantic_scholar_block, {"until": 9e18}), patch("papers._metadata_json") as call:
            self.assertEqual(papers.search_semantic_scholar("wormhole"), [])
        call.assert_not_called()

    def test_abstracts_come_back_by_doi_and_failure_is_not_an_empty_answer(self):
        reply = {"results": [{"doi": "https://doi.org/10.1234/A", "abstract_inverted_index": {"Negative": [0], "energy": [1]}}]}
        with patch("papers._metadata_json", return_value=reply):
            self.assertEqual(papers.fetch_abstracts(["10.1234/a", "10.1234/b", "arxiv:1234.5678"]), {"10.1234/a": "Negative energy"})
        with patch("papers._metadata_json", return_value={}):
            self.assertIsNone(papers.fetch_abstracts(["10.1234/a"]))

    def test_backfill_marks_papers_once_and_keeps_them_when_openalex_cannot_be_asked(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            library = [paper("10.1234/a", "A"), paper("10.1234/b", "B"), paper("10.1234/c", "C", "Has one.")]
            with lab.db:
                for record in library:
                    lab.db.execute("INSERT INTO papers VALUES (?,?,?)", (record["id"], json.dumps(record), 0))
            self.assertEqual(lab._fill_abstracts(library, lambda ids: None), 0)
            self.assertFalse(any(record.get("abstract_checked") for record in library))
            asked = []
            self.assertEqual(lab._fill_abstracts(library, lambda ids: asked.append(ids) or {"10.1234/a": "Found."}), 1)
            self.assertEqual(asked, [["10.1234/a", "10.1234/b"]])
            saved = {row[0]: json.loads(row[1]) for row in lab.db.execute("SELECT id, json FROM papers")}
            self.assertEqual(saved["10.1234/a"]["abstract"], "Found.")
            self.assertTrue(saved["10.1234/b"]["abstract_checked"])
            self.assertEqual(lab._fill_abstracts(library, lambda ids: self.fail("asked twice")), 0)


class RetrievalTestTests(unittest.TestCase):
    def test_scores_and_missing_papers(self):
        library = [paper("10.1103/physrevd.46.603", "Chronology protection conjecture")]
        library += [paper(f"10.1234/x{i}", f"Other {i}") for i in range(5)]
        cases = (("chronology protection", ["10.1103/physrevd.46.603"], "words"),
                 ("something absent", ["10.9/none"], "paraphrase"))
        summary, rows = retrieval_bench.evaluate(papers.rank_papers, library, cases)
        self.assertEqual((summary["cases"], summary["missing"], summary["top10"], summary["mrr"]), (1, 1, 1.0, 1.0))
        self.assertTrue(rows[1]["missing"])

    def test_cases_are_well_formed(self):
        self.assertGreaterEqual(len(retrieval_bench.CASES), 40)
        for query, targets, kind in retrieval_bench.CASES:
            self.assertTrue(query and targets)
            self.assertIn(kind, ("words", "paraphrase"))


if __name__ == "__main__":
    unittest.main()

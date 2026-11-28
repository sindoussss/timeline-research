"""Full-text passages: reading ar5iv HTML, splitting, searching, and checking the writer's citations."""
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import corpus
import precheck
import teacher
from test_embeddings import FakeEmbedder, FakeReranker
from test_research import JOURNAL

HTML = """<html><body>
<div class="ltx_abstract"><h6 class="ltx_title ltx_title_abstract">Abstract</h6>
<p class="ltx_p">We bound the size of traversable wormhole throats using quantum inequalities for scalar fields.</p></div>
<section class="ltx_section"><h2 class="ltx_title ltx_title_section"><span class="ltx_tag">2 </span>Quantum inequalities</h2>
<div class="ltx_para"><p class="ltx_p">The energy density obeys
<math alttext="\\langle\\rho\\rangle\\geq-\\frac{3}{32\\pi^{2}t_{0}^{4}}"><mi>junk</mi></math>
for every sampling time and every state of the field.</p></div>
</section>
<section class="ltx_bibliography"><div class="ltx_para"><p class="ltx_p">[1] A reference that must not appear in any passage.</p></div></section>
</body></html>"""


class ReadingTests(unittest.TestCase):
    def test_sections_maths_and_no_bibliography(self):
        paragraphs = corpus.read_paragraphs(HTML)
        self.assertEqual([section for section, _ in paragraphs], ["Abstract", "Quantum inequalities"])
        self.assertIn("$\\langle\\rho\\rangle\\geq-\\frac{3}{32\\pi^{2}t_{0}^{4}}$", paragraphs[1][1])
        self.assertNotIn("junk", paragraphs[1][1])
        self.assertFalse(any("reference that must not" in text for _, text in paragraphs))

    def test_splitting_keeps_sections_apart_and_cuts_long_paragraphs(self):
        long = " ".join(f"word{i}" for i in range(500))
        passages = corpus.split_passages([("Intro", "short one " * 5), ("Intro", "short two " * 5), ("Body", long)])
        self.assertEqual(passages[0][0], "Intro")
        self.assertIn("short two", passages[0][1])                   # Short paragraphs of a section are joined.
        self.assertTrue(all(len(text.split()) <= 1.5 * corpus.PASSAGE_WORDS for _, text in passages))
        self.assertEqual({section for section, _ in passages}, {"Intro", "Body"})


class CorpusTests(unittest.TestCase):
    def test_papers_are_read_once_and_searched_by_meaning(self):
        key = [{"id": "arxiv:gr-qc/9510071", "title": "Quantum field theory constrains traversable wormhole geometries",
                "year": 1996},
               {"id": "10.1234/clock", "title": "Optical clocks", "year": 2010}]
        with tempfile.TemporaryDirectory() as directory, closing(corpus.Corpus(Path(directory) / "p.sqlite3")) as store, \
                patch.object(corpus, "FETCH_GAP_SECONDS", 0), \
                patch("corpus.fetch_full_text", side_effect=lambda arxiv_id: corpus.read_paragraphs(HTML)), \
                patch("corpus.arxiv_versions", return_value={}), \
                patch("corpus.standing", return_value={"arxiv:gr-qc/9510071": (500, "Physical Review D")}):
            fake = FakeEmbedder()
            self.assertEqual(store.add_papers(key, fake, budget=5), 1)
            self.assertEqual(store.add_papers(key, fake, budget=5), 0)          # Never fetched twice.
            summary = store.summary()
            self.assertEqual((summary["papers_read"], summary["papers_tried"]), (1, 2))
            found = store.search("wormhole throat quantum inequality", fake, FakeReranker("throat"), limit=3)
            self.assertTrue(found and found[0]["paper_id"] == "arxiv:gr-qc/9510071")
            self.assertTrue(all(passage["relevance"] >= corpus.MIN_RELEVANCE for passage in found))
            # The gate: an off-topic question, or no working reranker, gives the writer no passages at all.
            self.assertEqual(store.search("optical clocks", fake, FakeReranker("not in any passage"), limit=3), [])
            self.assertEqual(store.search("wormhole throat", fake, None, limit=3), [])
            prompt = corpus.passages_for_prompt(found, words=5)
            self.assertEqual(prompt[0]["ref"], "P1")
            self.assertTrue(prompt[0]["text"].endswith("…"))
            self.assertIn("(1996)", prompt[0]["paper"])


class CitationTests(unittest.TestCase):
    CONTEXT = {"evidence_passages": [{"ref": "P1", "paper": "A (1996)", "section": "S", "text": "t"},
                                     {"ref": "P2", "paper": "B (2001)", "section": "S", "text": "t"}]}

    def test_cited_numbers_are_found_in_any_field(self):
        self.assertEqual(corpus.cited({"learned": "x [P1] and [P2]", "idea": "y [P12]", "idea_value": 3}), {1, 2, 12})

    def test_unknown_citations_and_uncited_learning_are_sent_back(self):
        entry = {**json.loads(JOURNAL), "learned": "Quantum inequalities bound the throat [P3]."}
        found = precheck.problems(entry, self.CONTEXT)
        self.assertTrue(any("[P3]" in problem and "only [P1] to [P2]" in problem for problem in found))
        uncited = {**json.loads(JOURNAL), "learned": "Quantum inequalities bound the throat."}
        self.assertTrue(any("cites no passage" in problem for problem in precheck.problems(uncited, self.CONTEXT)))
        good = {**json.loads(JOURNAL), "learned": "Quantum inequalities bound the throat [P1]."}
        self.assertFalse(any("[P" in problem or "cites no passage" in problem for problem in precheck.problems(good, self.CONTEXT)))
        self.assertFalse(any("cites no passage" in problem for problem in precheck.problems(uncited, {})))   # No passages given.

    def test_teacher_reports_whether_citations_hold(self):
        base = {"verdict": "disagree", "physics_errors": "[P1] says the opposite.", "idea_assessment": "x", "advice": "y",
                "idea_holds": "no", "idea_is_known": "well known"}
        self.assertEqual(teacher.parse_journal(json.dumps({**base, "citations": "not supported"}))["citations"], "not supported")
        self.assertEqual(teacher.parse_journal(json.dumps(base))["citations"], "none cited")     # Older answers.
        self.assertIn("evidence_passages", teacher.journal_request({"context": self.CONTEXT, "entry": {}}))


if __name__ == "__main__":
    unittest.main()

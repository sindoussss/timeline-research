"""Search by meaning, with a fake embedder so no model or server is needed."""
import tempfile
import unittest
from array import array
from contextlib import closing
from pathlib import Path

import embeddings

TOPICS = {"wormhole": 0, "quantum inequality": 0, "throat": 0, "clock": 1, "redshift": 1, "warp": 2}


class FakeEmbedder:
    """A vector per topic: texts about the same topic point the same way, whatever their exact words."""

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        vectors = []
        for text in texts:
            vector = [0.0] * embeddings.DIMENSIONS
            for word, axis in TOPICS.items():
                if word in text.lower():
                    vector[axis] += 1.0
            vector[embeddings.DIMENSIONS - 1] = 0.01
            vectors.append(embeddings._unit(vector))
        return vectors


def paper(paper_id, title, abstract=""):
    return {"id": paper_id, "title": title, "abstract": abstract}


LIBRARY = [
    paper("10.1234/qft", "Quantum field theory constrains throat geometries"),        # no keyword overlap below
    paper("10.1234/clock", "Gravitational redshift of optical clocks"),
    paper("10.1234/warp", "Warp drive energy"),
] + [paper(f"10.1234/x{i}", f"Ford and Roman papers volume {i}") for i in range(10)]


class MeaningSearchTests(unittest.TestCase):
    def test_vectors_are_unit_length_and_cut_to_the_kept_dimensions(self):
        vector = embeddings._unit([3.0, 4.0] + [0.0] * 1000)
        self.assertEqual(len(vector), embeddings.DIMENSIONS)
        self.assertAlmostEqual(sum(x * x for x in vector), 1.0, places=5)

    def test_index_adds_only_new_or_changed_papers(self):
        with tempfile.TemporaryDirectory() as directory, closing(embeddings.VectorIndex(Path(directory) / "v.sqlite3")) as index:
            fake = FakeEmbedder()
            self.assertEqual(index.add(LIBRARY, fake), len(LIBRARY))
            self.assertEqual(index.add(LIBRARY, fake), 0)
            changed = [{**LIBRARY[0], "abstract": "Now with an abstract about the wormhole throat."}] + LIBRARY[1:]
            self.assertEqual(index.add(changed, fake), 1)
            self.assertEqual(index.count(), len(LIBRARY))

    def test_meaning_finds_a_paper_that_shares_no_words_with_the_query(self):
        with tempfile.TemporaryDirectory() as directory, closing(embeddings.VectorIndex(Path(directory) / "v.sqlite3")) as index:
            fake = FakeEmbedder()
            index.add(LIBRARY, fake)
            query = "Ford Roman wormhole"
            keyword_only = embeddings.hybrid_rank(query, LIBRARY, 5)
            self.assertNotIn("10.1234/qft", [record["id"] for record in keyword_only])
            hybrid = embeddings.hybrid_rank(query, LIBRARY, 5, index, fake)
            self.assertIn("10.1234/qft", [record["id"] for record in hybrid][:3])
            self.assertTrue(all("score" in record and "url" in record for record in hybrid))

    def test_search_falls_back_to_keywords_when_the_model_fails(self):
        class Broken:
            def embed(self, texts):
                raise OSError("server down")

        with tempfile.TemporaryDirectory() as directory, closing(embeddings.VectorIndex(Path(directory) / "v.sqlite3")) as index:
            ranked = embeddings.hybrid_rank("optical clocks redshift", LIBRARY, 3, index, Broken())
            self.assertEqual(ranked[0]["id"], "10.1234/clock")

    def test_stored_vectors_survive_reopening(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v.sqlite3"
            with closing(embeddings.VectorIndex(path)) as index:
                index.add(LIBRARY[:2], FakeEmbedder())
            with closing(embeddings.VectorIndex(path)) as index:
                ids = [paper_id for paper_id, _ in index.search(array("f", FakeEmbedder().embed(["clock"])[0]), 1)]
                self.assertEqual(ids, ["10.1234/clock"])


class FakeReranker:
    def __init__(self, favourite):
        self.favourite = favourite

    def scores(self, query, texts):
        return [5.0 if self.favourite in text else -5.0 for text in texts]


class RerankTests(unittest.TestCase):
    CANDIDATES = [{"id": f"10.1234/{i}", "title": f"Paper {i}", "abstract": ""} for i in range(10)]

    def test_the_reranker_lifts_a_paper_it_rates_highly(self):
        ranked = embeddings.rerank("q", self.CANDIDATES, FakeReranker("Paper 7"), 5)
        positions = [record["id"] for record in ranked]
        self.assertEqual(positions.index("10.1234/7"), 3)                # Up from 8th to 4th: a blend, not a takeover.
        self.assertEqual(positions[0], "10.1234/0")                      # The blend keeps the original leader.
        self.assertEqual(len(ranked), 5)
        self.assertIn("rerank_score", ranked[0])

    def test_without_a_reranker_or_when_it_fails_the_order_is_unchanged(self):
        class Broken:
            def scores(self, query, texts):
                raise OSError("down")

        for reranker in (None, Broken()):
            self.assertEqual(embeddings.rerank("q", self.CANDIDATES, reranker, 3), self.CANDIDATES[:3])


if __name__ == "__main__":
    unittest.main()

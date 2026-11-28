"""Search by meaning: a local embedding model turns each paper's title and abstract into a vector, and a search
phrase into another; papers whose vectors point the same way are about the same thing, even with no words in
common. Results are fused with keyword search (papers.rank_papers), since each finds what the other misses.

The model (nomic-embed-text v1.5, 146 MB) runs in llama.cpp's llama-server on the laptop, so no text leaves
it. Vectors live in vectors.sqlite3 in the data folder, apart from the lab database. All 768 numbers are
kept: on the retrieval test, cutting to 256 (which this model allows) lost a little ranking quality and saved
under half a second per search. A search over 11,000 papers takes about 1.5 s.

A reranker (bge-reranker-v2-m3, 636 MB) then reads the query with each of the best 50 candidates and scores how
well each answers it; its order is blended with the fused order. That adds about 2.7 s per search.
"""
import json
import math
import os
import sqlite3
import subprocess
import threading
import time
from array import array
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import papers

DIMENSIONS = 768
PORT = 8767
BATCH = 32
MAX_DOCUMENT_CHARS = 1500
RRF_K = 60                       # Reciprocal rank fusion constant (Cormack et al. 2009).
CANDIDATES = 100                 # How deep each list goes before fusing.
INFERENCE = Path(__file__).resolve().parent.parent.parent / "work" / "lab-inference"
MODEL = INFERENCE / "embedding-model" / "nomic-embed-text-v1.5.Q8_0.gguf"
SERVER = INFERENCE / "llama-b12722-win-vulkan-x64" / "llama-server.exe"


def document_text(paper):
    title, abstract = str(paper.get("title") or ""), str(paper.get("abstract") or "")
    return "search_document: " + (title + ". " + abstract)[:MAX_DOCUMENT_CHARS]


def _unit(vector):
    vector = vector[:DIMENSIONS]
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return array("f", (x / norm for x in vector))


class LocalServer:
    """A llama-server on this laptop for one model. Starts it if asked and none is running on the port."""

    MODEL = MODEL
    ARGUMENTS = ("--embedding", "--pooling", "mean", "-c", "8192", "-b", "2048", "-ub", "2048", "--parallel", "4")

    def __init__(self, port=PORT):
        self.url = f"http://127.0.0.1:{port}"
        self.process = None
        self.lock = threading.Lock()

    def healthy(self):
        try:
            with urlopen(self.url + "/health", timeout=2) as response:
                return json.loads(response.read()).get("status") == "ok"
        except (OSError, URLError, ValueError):
            return False

    def start(self, wait=60):
        """Start llama-server with this model if it is installed and not already running."""
        if self.healthy():
            return True
        if not (self.MODEL.is_file() and SERVER.is_file()):
            return False
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self.process = subprocess.Popen(
                    [str(SERVER), "-m", str(self.MODEL), *self.ARGUMENTS, "--host", "127.0.0.1",
                     "--port", self.url.rsplit(":", 1)[1], "-ngl", "99"],
                    cwd=str(SERVER.parent), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
        deadline = time.time() + wait
        while time.time() < deadline:
            if self.healthy():
                return True
            time.sleep(1)
        return False

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.process.terminate()
            self.process = None

    def _post(self, path, payload, timeout=120):
        request = Request(self.url + path, data=json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())


class Embedder(LocalServer):
    """nomic-embed-text v1.5: one vector per text."""

    def embed(self, texts):
        """Unit vectors (first DIMENSIONS numbers) for each text, in order."""
        data = self._post("/v1/embeddings", {"input": list(texts)})["data"]
        return [_unit(item["embedding"]) for item in sorted(data, key=lambda item: item["index"])]


RERANK_MODEL = INFERENCE / "reranker-model" / "bge-reranker-v2-m3-Q8_0.gguf"
RERANK_PORT = 8768
RERANK_DEPTH = 50     # The reranker reads this many of the best candidates.


class Reranker(LocalServer):
    """bge-reranker-v2-m3 (636 MB): reads the query and one paper together and scores how well the paper answers
    it. Slower than comparing vectors, so it only reorders the best RERANK_DEPTH candidates."""

    MODEL = RERANK_MODEL
    ARGUMENTS = ("--reranking", "-c", "8192", "-b", "4096", "-ub", "4096", "--parallel", "8")

    def __init__(self, port=RERANK_PORT):
        super().__init__(port)

    def scores(self, query, texts):
        """A relevance score for each text, in order (higher is better)."""
        results = self._post("/v1/rerank", {"query": query, "documents": list(texts)}, timeout=300)["results"]
        by_index = {item["index"]: item["relevance_score"] for item in results}
        return [by_index[index] for index in range(len(texts))]


def rerank(query, candidates, reranker, limit):
    """Blend the candidates' current order with the reranker's order by reciprocal rank. On the retrieval test
    the blend beat both the reranker's order alone and the order without it, on both case sets."""
    if not candidates or reranker is None:
        return candidates[:limit]
    texts = [(str(record.get("title") or "") + ". " + str(record.get("abstract") or ""))[:MAX_DOCUMENT_CHARS]
             for record in candidates]
    try:
        scores = reranker.scores(query[:500], texts)
    except (OSError, URLError, ValueError, KeyError):
        return candidates[:limit]
    by_score = sorted(range(len(candidates)), key=lambda index: -scores[index])
    reranked = {index: position for position, index in enumerate(by_score, 1)}
    blended = sorted(range(len(candidates)),
                     key=lambda index: -(1 / (RRF_K + index + 1) + 1 / (RRF_K + reranked[index])))
    return [{**candidates[index], "rerank_score": round(scores[index], 3)} for index in blended[:limit]]


class VectorIndex:
    """Paper vectors in their own SQLite file. A vector is redone when the paper's text changes."""

    def __init__(self, path):
        self.path = Path(path)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS vectors (id TEXT PRIMARY KEY, digest TEXT NOT NULL, "
                            "vector BLOB NOT NULL)")
        self._cache = None

    @staticmethod
    def digest(paper):
        import hashlib

        # The vector size is part of the digest, so changing DIMENSIONS re-embeds every paper.
        return hashlib.sha1(f"{DIMENSIONS}|{document_text(paper)}".encode("utf-8")).hexdigest()[:16]

    def close(self):
        self.db.close()

    def count(self):
        with self.lock:
            return self.db.execute("SELECT count(*) FROM vectors").fetchone()[0]

    def missing(self, library):
        with self.lock:
            known = dict(self.db.execute("SELECT id, digest FROM vectors"))
        return [paper for paper in library if paper.get("id") and known.get(paper["id"]) != self.digest(paper)]

    def add(self, library, embedder, limit=None, should_stop=lambda: False):
        """Embed papers that have no vector, or whose text changed. Returns how many were added."""
        todo = self.missing(library)[:limit]
        added = 0
        for start in range(0, len(todo), BATCH):
            if should_stop():
                break
            batch = todo[start:start + BATCH]
            vectors = embedder.embed(document_text(paper) for paper in batch)
            with self.lock, self.db:
                self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?,?,?)",
                                    [(paper["id"], self.digest(paper), vector.tobytes())
                                     for paper, vector in zip(batch, vectors)])
            added += len(batch)
            self._cache = None
        return added

    def _vectors(self):
        if self._cache is None:
            with self.lock:
                rows = self.db.execute("SELECT id, vector FROM vectors").fetchall()
            ids, flat = [], array("f")
            for paper_id, blob in rows:
                vector = array("f")
                vector.frombytes(blob)
                if len(vector) == DIMENSIONS:
                    ids.append(paper_id)
                    flat.extend(vector)
            self._cache = (ids, flat)
        return self._cache

    def search(self, query_vector, limit=CANDIDATES, allowed=None):
        """[(paper id, cosine)] for the closest papers. allowed: optional set of ids to consider."""
        ids, flat = self._vectors()
        query = list(query_vector)
        scores = []
        for index, paper_id in enumerate(ids):
            if allowed is not None and paper_id not in allowed:
                continue
            offset = index * DIMENSIONS
            scores.append((sum(map(float.__mul__, query, flat[offset:offset + DIMENSIONS])), paper_id))
        scores.sort(reverse=True)
        return [(paper_id, round(score, 4)) for score, paper_id in scores[:limit]]


def hybrid_rank(query, library, limit=8, index=None, embedder=None):
    """Keyword ranking and vector ranking fused by reciprocal rank. Falls back to keywords alone when the
    index or the embedding server is unavailable, so search never stops working."""
    keyword = papers.rank_papers(query, library, CANDIDATES, group_titles=False)
    if index is None or embedder is None or not isinstance(query, str) or not query.strip():
        return papers.rank_papers(query, library, limit)
    try:
        query_vector = embedder.embed(["search_query: " + query[:500]])[0]
    except (OSError, URLError, ValueError, KeyError):
        return papers.rank_papers(query, library, limit)
    by_id = {}
    for paper in library:
        paper_id = papers._paper_id(paper.get("id"))
        if paper_id and (paper_id not in by_id or (paper.get("abstract") and not by_id[paper_id].get("abstract"))):
            by_id[paper_id] = paper
    meaning = index.search(query_vector, CANDIDATES, allowed=set(by_id) | {p.get("id") for p in library})
    fused = {}
    for rank, record in enumerate(keyword, 1):
        fused[record["id"]] = fused.get(record["id"], 0) + 1 / (RRF_K + rank)
    for rank, (paper_id, _) in enumerate(meaning, 1):
        paper_id = papers._paper_id(paper_id) or paper_id
        fused[paper_id] = fused.get(paper_id, 0) + 1 / (RRF_K + rank)
    # Rank the fused set with rank_papers' own record format and title grouping.
    order = sorted(fused, key=lambda paper_id: -fused[paper_id])
    records = {record["id"]: record for record in keyword}
    chosen = []
    for paper_id in order:
        record = records.get(paper_id)
        if record is None and paper_id in by_id:
            paper = by_id[paper_id]
            record = papers._record(paper_id, paper.get("title", ""), paper.get("year"), paper.get("source", ""),
                                    paper.get("abstract", ""), paper.get("provider", ""), paper.get("provider_id", ""))
            if paper.get("evidence_kind"):
                record["evidence_kind"] = paper["evidence_kind"]
        if record is not None:
            chosen.append({**record, "score": round(fused[paper_id] * 1000, 3)})
    return papers.group_versions(chosen, limit)

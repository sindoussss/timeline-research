"""Full text of the key papers, split into passages the writer can read and must cite.

Titles and abstracts say what a paper claims, not how. To reason from the literature the writer needs the
derivations, assumptions and limits inside the papers. This module:

1. picks the key papers: the best matches for the lab's core research questions;
2. finds an arXiv version (directly, or through OpenAlex for journal DOIs), since arXiv full text is open;
3. reads the paper from ar5iv (arXiv's HTML rendering, with every equation's LaTeX source), at most one
   request every 3 seconds as arXiv asks;
4. splits it into passages of about 200 words, labelled with their section, and embeds each one.

At journal time, passages for the entry's question are found by meaning, reordered by the reranker, and
given to the writer as [P1], [P2], ... (see passages_for). Full texts stay in passages.sqlite3 in the data
folder and are never published.
"""
import json
import re
import sqlite3
import threading
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import embeddings
import papers

FETCH_GAP_SECONDS = 3            # arXiv asks automated clients for no more than one request every 3 s.
MAX_PAGE_BYTES = 20_000_000
PASSAGE_WORDS = 200
KEY_PAPERS = 100
PASSAGES_PER_ENTRY = 6
# Only established papers are given to the writer. In a test, passages from speculative or barely cited papers
# made the writer back away from settled physics (24/24 correct without passages, 21/24 with them).
MIN_CITATIONS = 10
# The reranker's score for a passage against the question (a logit: an on-topic passage scored -0.75 where
# unrelated ones scored -5 and -11). Passages below this are left out; often that means no passages at all.
MIN_RELEVANCE = -2.0
FULL_TEXT_HOSTS = {"ar5iv.labs.arxiv.org", "ar5iv.org", "arxiv.org"}
SKIP_CLASSES = ("ltx_bibliography", "ltx_page_footer", "ltx_authors", "ltx_dates", "ltx_role_institutetext",
                "ltx_acknowledgements", "ltx_navbar")
# The lab's core questions, one per area it studies; the best matches for each are the key papers.
CORE_QUESTIONS = (
    "quantum energy inequalities and traversable wormholes", "wormhole time machine construction",
    "chronology protection and vacuum polarization", "closed timelike curves in general relativity",
    "Deutsch closed timelike curves quantum information", "postselected closed timelike curves",
    "no-signalling theorem and entanglement", "retrocausality in quantum mechanics",
    "Casimir effect negative energy measurements", "averaged null energy condition proof",
    "Alcubierre warp drive energy requirements", "Gott cosmic string time machine",
    "Kerr black hole interior and Cauchy horizon stability", "Godel universe causality violation",
    "tachyons and causality paradoxes", "Novikov self-consistency principle",
    "time dilation tests with clocks and ions", "relativistic rocket and interstellar travel",
    "time travel paradoxes in quantum theory", "superluminal signalling with closed timelike curves",
)


class _Reader(HTMLParser):
    """ar5iv HTML to (section title, paragraph text). Equations become $LaTeX$ from their alttext."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.section, self.buffer = [], "Abstract", []
        self.skip_depth = 0              # Inside a skipped block (bibliography, footer, ...).
        self.math_depth = 0              # Inside <math>: its text is replaced by the alttext.
        self.title_depth = 0             # Inside a section heading.
        self.title_parts = []
        self.para_depth = 0
        self.stack = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        # Whole class names only: the article itself carries "ltx_authors_1line", which is not "ltx_authors".
        classes = set((attrs.get("class") or "").split())
        skipping = self.skip_depth or bool(classes.intersection(SKIP_CLASSES))
        self.stack.append((tag, skipping and not self.skip_depth, bool(classes & {"ltx_para", "ltx_abstract"}),
                           tag in ("h1", "h2", "h3", "h4") and "ltx_title" in classes))
        if skipping and not self.skip_depth:
            self.skip_depth = 1
            return
        if self.skip_depth:
            return
        if tag == "math":
            self.math_depth += 1
            if self.math_depth == 1 and attrs.get("alttext"):
                self._text(" $" + " ".join(attrs["alttext"].split()) + "$ ")
        if self.stack[-1][2]:
            self.para_depth += 1
        if self.stack[-1][3]:
            self.title_depth += 1
            self.title_parts = []

    def handle_endtag(self, tag):
        while self.stack:
            opened, started_skip, para, title = self.stack.pop()
            if started_skip:
                self.skip_depth = 0
            elif not self.skip_depth:
                if opened == "math":
                    self.math_depth = max(0, self.math_depth - 1)
                if title:
                    self.title_depth -= 1
                    heading = " ".join("".join(self.title_parts).split())
                    if heading:
                        self.section = re.sub(r"^[\dA-Z.]+\s+", "", heading)[:120] or heading[:120]
                if para:
                    self.para_depth -= 1
                    if self.para_depth == 0:
                        text = " ".join("".join(self.buffer).split())
                        if len(text.split()) >= 8:
                            self.out.append((self.section, text))
                        self.buffer = []
            if opened == tag:
                break

    def handle_data(self, data):
        if self.skip_depth or self.math_depth:
            return
        if self.title_depth:
            self.title_parts.append(data)
        elif self.para_depth:
            self.buffer.append(data)

    def _text(self, text):
        if self.para_depth:
            self.buffer.append(text)


def read_paragraphs(html):
    reader = _Reader()
    reader.feed(html)
    return reader.out


def split_passages(paragraphs, words=PASSAGE_WORDS):
    """Join paragraphs of one section into passages of about `words` words; long paragraphs are cut."""
    passages, section, current = [], None, []
    for heading, text in paragraphs:
        if heading != section and current:
            passages.append((section, " ".join(current)))
            current = []
        section = heading
        tokens = text.split()
        while len(tokens) > 1.5 * words:
            if current:
                passages.append((section, " ".join(current)))
                current = []
            passages.append((section, " ".join(tokens[:words])))
            tokens = tokens[words:]
        if current and len(" ".join(current).split()) + len(tokens) > words:
            passages.append((section, " ".join(current)))
            current = []
        current.append(" ".join(tokens))
    if current:
        passages.append((section, " ".join(current)))
    return passages


def _get(url, timeout=60):
    host = urlsplit(url).netloc
    if host not in FULL_TEXT_HOSTS:
        return None
    request = Request(url, headers={"User-Agent": "LocalTimeTravelLab/1.0 (research use)"})
    try:
        with urlopen(request, timeout=timeout) as response:
            if urlsplit(response.geturl()).netloc not in FULL_TEXT_HOSTS:
                return None
            body = response.read(MAX_PAGE_BYTES + 1)
    except (HTTPError, URLError, OSError, ValueError):
        return None
    return body.decode("utf-8", "replace") if len(body) <= MAX_PAGE_BYTES else None


def fetch_full_text(arxiv_id):
    """Paragraphs of one arXiv paper, from ar5iv or else arXiv's own HTML. [] when a page came back without
    full text; None when neither site answered (slow or refusing), so the paper is tried again later."""
    answered = False
    for url in (f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}", f"https://arxiv.org/html/{arxiv_id}"):
        html = _get(url)
        answered = answered or html is not None
        if html and "ltx_para" in html:
            return read_paragraphs(html)
    return [] if answered else None


def standing(paper_ids):
    """{paper id: (times cited, venue)} from OpenAlex, one request per 50. arXiv-only papers are looked up by
    their arXiv DOI (10.48550/arXiv.<id>), which OpenAlex indexes."""
    import os

    lookup = {}
    for paper_id in paper_ids:
        doi = (f"10.48550/arxiv.{paper_id.removeprefix('arxiv:')}" if paper_id.startswith("arxiv:")
               else papers._doi_id(paper_id))
        if doi:
            lookup[doi] = paper_id
    found, dois = {}, list(lookup)
    for start in range(0, len(dois), 50):
        if time.time() < papers._openalex_block["until"]:
            break
        params = {"filter": "doi:" + "|".join(dois[start:start + 50]), "per_page": 50,
                  "select": "doi,cited_by_count,primary_location"}
        items = papers._metadata_json(papers._OPENALEX_ENDPOINT, params,
                                      api_key=os.environ.get("OPENALEX_API_KEY", "").strip()).get("results")
        for item in items if isinstance(items, list) else []:
            doi = papers._doi_id(item.get("doi")) if isinstance(item, dict) else ""
            if doi in lookup and isinstance(item.get("cited_by_count"), int):
                source = (item.get("primary_location") or {}).get("source") or {}
                found[lookup[doi]] = (item["cited_by_count"], str(source.get("display_name") or "")[:120])
    return found


def arxiv_versions(dois):
    """{doi: arXiv id} for journal papers that also have an arXiv version, from OpenAlex (one request per 50)."""
    import os

    dois = [doi for doi in dois if papers._doi_id(doi)]
    found = {}
    for start in range(0, len(dois), 50):
        if time.time() < papers._openalex_block["until"]:
            break
        params = {"filter": "doi:" + "|".join(dois[start:start + 50]), "per_page": 50, "select": "doi,locations"}
        items = papers._metadata_json(papers._OPENALEX_ENDPOINT, params,
                                      api_key=os.environ.get("OPENALEX_API_KEY", "").strip()).get("results")
        for item in items if isinstance(items, list) else []:
            doi = papers._doi_id(item.get("doi")) if isinstance(item, dict) else ""
            for location in item.get("locations") or [] if doi else []:
                identifier = papers._arxiv_identifier(str((location or {}).get("landing_page_url") or ""))
                if identifier:
                    found[doi] = identifier[1]
                    break
    return found


class Corpus:
    def __init__(self, path):
        self.db = sqlite3.connect(Path(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS sources (paper_id TEXT PRIMARY KEY, arxiv_id TEXT, title TEXT, year INTEGER,
                    status TEXT NOT NULL, at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS passages (id INTEGER PRIMARY KEY AUTOINCREMENT, paper_id TEXT NOT NULL,
                    section TEXT NOT NULL, text TEXT NOT NULL, vector BLOB);
                CREATE INDEX IF NOT EXISTS passages_paper ON passages(paper_id);
            """)
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(sources)")}
            if "cites" not in columns:
                self.db.execute("ALTER TABLE sources ADD COLUMN cites INTEGER")
                self.db.execute("ALTER TABLE sources ADD COLUMN venue TEXT")
        self._cache = None

    def close(self):
        self.db.close()

    def summary(self):
        with self.lock:
            read = self.db.execute("SELECT count(*) FROM sources WHERE status='read'").fetchone()[0]
            usable = self.db.execute("SELECT count(*) FROM sources WHERE status='read' AND cites >= ?",
                                     (MIN_CITATIONS,)).fetchone()[0]
            tried = self.db.execute("SELECT count(*) FROM sources").fetchone()[0]
            count = self.db.execute("SELECT count(*) FROM passages").fetchone()[0]
        return {"papers_read": read, "papers_established": usable, "papers_tried": tried, "passages": count}

    RETRY_AFTER = 6 * 60 * 60     # A paper whose fetch failed is tried again after this long.

    def tried(self):
        with self.lock:
            return {row[0] for row in self.db.execute(
                "SELECT paper_id FROM sources WHERE status <> 'fetch failed' OR at > ?", (time.time() - self.RETRY_AFTER,))}

    def key_papers(self, library, rank, limit=KEY_PAPERS, per_question=8):
        """The best matches for each core question, interleaved so every area is covered, without repeats."""
        lists = [rank(question, library, per_question) for question in CORE_QUESTIONS]
        chosen, seen = [], set()
        for position in range(per_question):
            for found in lists:
                if position < len(found) and found[position]["id"] not in seen:
                    seen.add(found[position]["id"])
                    chosen.append(found[position])
        return chosen[:limit]

    def add_papers(self, candidates, embedder, budget=5, should_stop=lambda: False):
        """Read up to `budget` key papers not tried before: find arXiv text, split, embed. Returns papers read."""
        todo = [paper for paper in candidates if paper["id"] not in self.tried()][:max(budget, 0)]
        if not todo:
            return 0
        mapped = arxiv_versions([paper["id"] for paper in todo if not paper["id"].startswith("arxiv:")])
        done = 0
        for paper in todo:
            if should_stop():
                break
            arxiv_id = paper["id"].removeprefix("arxiv:") if paper["id"].startswith("arxiv:") else mapped.get(paper["id"])
            paragraphs = fetch_full_text(arxiv_id) if arxiv_id else []
            if arxiv_id:
                time.sleep(FETCH_GAP_SECONDS)
            passages = split_passages(paragraphs or [])
            vectors = []
            for start in range(0, len(passages), embeddings.BATCH):
                batch = passages[start:start + embeddings.BATCH]
                vectors += embedder.embed(f"search_document: {paper.get('title', '')} ({section}): {text}"[:2000]
                                          for section, text in batch)
            status = ("read" if passages else "no arXiv version" if not arxiv_id
                      else "fetch failed" if paragraphs is None else "no full text")
            with self.lock, self.db:
                self.db.execute("INSERT OR REPLACE INTO sources(paper_id, arxiv_id, title, year, status, at) "
                                "VALUES (?,?,?,?,?,?)",
                                (paper["id"], arxiv_id, paper.get("title", ""), paper.get("year"), status, time.time()))
                self.db.execute("DELETE FROM passages WHERE paper_id=?", (paper["id"],))
                self.db.executemany("INSERT INTO passages(paper_id, section, text, vector) VALUES (?,?,?,?)",
                                    [(paper["id"], section, text, vector.tobytes())
                                     for (section, text), vector in zip(passages, vectors)])
            self._cache = None
            done += bool(passages)
        self.update_standing()
        return done

    def update_standing(self):
        """Fetch citation counts and venues for read papers that do not have them yet."""
        with self.lock:
            missing = [row[0] for row in self.db.execute(
                "SELECT paper_id FROM sources WHERE status='read' AND cites IS NULL")]
        if not missing:
            return 0
        found = standing(missing)
        with self.lock, self.db:
            self.db.executemany("UPDATE sources SET cites=?, venue=? WHERE paper_id=?",
                                [(cites, venue, paper_id) for paper_id, (cites, venue) in found.items()])
        self._cache = None
        return len(found)

    def _vectors(self):
        if self._cache is None:
            from array import array

            with self.lock:
                rows = self.db.execute("SELECT p.id, p.paper_id, p.section, p.text, p.vector, s.title, s.year, "
                                       "s.cites, s.venue FROM passages p JOIN sources s ON s.paper_id = p.paper_id "
                                       "WHERE s.cites >= ?", (MIN_CITATIONS,)).fetchall()
            records, flat = [], array("f")
            for passage_id, paper_id, section, text, blob, title, year, cites, venue in rows:
                vector = array("f")
                vector.frombytes(blob)
                if len(vector) == embeddings.DIMENSIONS:
                    records.append({"passage": passage_id, "paper_id": paper_id, "section": section, "text": text,
                                    "title": title, "year": year, "cites": cites, "venue": venue})
                    flat.extend(vector)
            self._cache = (records, flat)
        return self._cache

    def search(self, query, embedder, reranker=None, limit=PASSAGES_PER_ENTRY, depth=30, per_paper=2,
               min_relevance=MIN_RELEVANCE):
        """The passages that best answer a question: by meaning, then scored by the reranker, keeping only those
        it rates at least `min_relevance`. At most `per_paper` passages come from one paper. Without a working
        reranker nothing can be gated, so nothing is returned: an off-topic passage is worse than none."""
        records, flat = self._vectors()
        if not records or reranker is None:
            return []
        dims = embeddings.DIMENSIONS
        query_vector = list(embedder.embed(["search_query: " + query[:500]])[0])
        scored = sorted(((sum(map(float.__mul__, query_vector, flat[i * dims:(i + 1) * dims])), i)
                         for i in range(len(records))), reverse=True)[:depth]
        candidates = [records[i] for _, i in scored]
        try:
            scores = reranker.scores(query[:500], [f"{c['title']} ({c['section']}): {c['text']}" for c in candidates])
        except (OSError, URLError, ValueError, KeyError):
            return []
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        candidates = [{**candidates[i], "relevance": round(scores[i], 2)} for i in order if scores[i] >= min_relevance]
        chosen, per = [], {}
        for passage in candidates:
            if per.get(passage["paper_id"], 0) < per_paper:
                per[passage["paper_id"]] = per.get(passage["paper_id"], 0) + 1
                chosen.append(passage)
            if len(chosen) == limit:
                break
        return chosen


def passages_for_prompt(passages, words=150):
    """[{"ref": "P1", "paper": "Title (year)", "section": ..., "text": ...}] for the writer, each cut to `words`."""
    out = []
    for number, passage in enumerate(passages, 1):
        text = passage["text"].split()
        standing_text = ", ".join(part for part in (
            passage.get("venue") or "", f"cited {passage['cites']} times" if passage.get("cites") is not None else "") if part)
        out.append({"ref": f"P{number}", "paper": f"{passage['title']} ({passage.get('year') or 'n.d.'})",
                    "standing": standing_text, "section": passage["section"],
                    "text": " ".join(text[:words]) + (" …" if len(text) > words else "")})
    return out


CITATION = re.compile(r"\[P(\d{1,2})\]")


def cited(entry):
    """Passage numbers cited anywhere in a journal entry's text fields."""
    found = set()
    for value in entry.values():
        if isinstance(value, str):
            found.update(int(number) for number in CITATION.findall(value))
    return found

"""Primary literature seeds and bounded, CPU-only metadata retrieval."""

import json
import math
import os
import re
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from html import unescape
from html.parser import HTMLParser
from http.client import HTTPException
from itertools import takewhile
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from xml.etree import ElementTree


_CROSSREF_ENDPOINT = "https://api.crossref.org/works"
_ARXIV_ENDPOINT = "https://export.arxiv.org/api/query"
_OPENALEX_ENDPOINT = "https://api.openalex.org/works"
_METADATA_ENDPOINTS = frozenset({_CROSSREF_ENDPOINT, _ARXIV_ENDPOINT, _OPENALEX_ENDPOINT})
_ARXIV_NAMESPACES = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_ARXIV_MIN_INTERVAL_S = 3
_ARXIV_LOCK = Lock()
_arxiv_last_request = -math.inf
_MAX_RESULTS = 8
_MAX_RESPONSE_BYTES = 512 * 1024
_NETWORK_TIMEOUT_S = 5
_MAX_QUERY_CHARS = 240
_RECENT_DAYS = 90
_MAX_TITLE_CHARS = 350
_MAX_ABSTRACT_CHARS = 1200
_DOI = re.compile(r"10\.\d{4,9}/[!-~]+", re.ASCII)
_DOI_PREFIX = re.compile(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", re.IGNORECASE)
_ARXIV_ID = re.compile(r"([0-9]{4}\.[0-9]{4,5}|[a-z][a-z0-9.-]+/[0-9]{7})(v[1-9][0-9]*)?", re.IGNORECASE | re.ASCII)
_OPENALEX_ID = re.compile(r"(?:https://openalex\.org/|openalex:)?(W[1-9][0-9]{0,19})", re.IGNORECASE | re.ASCII)
_INVISIBLE = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]")
_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset("a an and are as at be by for from how in is of on or the to using with".split())

_SEEDS = (
    (
        "10.1126/science.1192720", "Optical clocks and relativity", 2010, "Science",
        "Comparisons of optical clocks resolved the change in tick rate from small relative motions "
        "and from a height difference of roughly one-third of a meter.",
    ),
    (
        "10.1038/s41586-021-04349-7", "Resolving the gravitational redshift across a millimetre-scale atomic sample",
        2022, "Nature", "An ultracold strontium optical clock resolved a height-dependent frequency gradient "
        "consistent with gravitational redshift across a single millimetre-scale sample.",
    ),
    (
        "10.1103/physrevapplied.21.l061001", "Long-distance chronometric leveling with a portable optical clock",
        2024, "Physical Review Applied", "A fiber-linked comparison of two strontium optical lattice clocks "
        "457 kilometers apart estimated their geopotential difference from gravitational redshift.",
    ),
    (
        "10.1103/physrevlett.121.231101", "Gravitational Redshift Test Using Eccentric Galileo Satellites",
        2018, "Physical Review Letters", "Variations in the gravitational potential along two eccentric Galileo "
        "satellite orbits provided a test of relativistic redshift using onboard atomic clocks.",
    ),
    (
        "10.1103/physrevlett.45.2081", "Test of Relativistic Gravitation with a Space-Borne Hydrogen Maser",
        1980, "Physical Review Letters", "A rocket-borne hydrogen maser measured the relativistic frequency "
        "shift up to an altitude of about 10,000 kilometers.",
    ),
    (
        "10.1126/science.177.4044.168", "Around-the-World Atomic Clocks: Observed Relativistic Time Gains",
        1972, "Science", "Cesium clocks flown east and west around the Earth accumulated different elapsed "
        "times, consistent with combined gravitational and kinematic time dilation.",
    ),
    (
        "10.1103/physrevlett.113.120405", "Test of Time Dilation Using Stored Li⁺ Ions as Clocks at Relativistic Speed",
        2014, "Physical Review Letters", "Laser spectroscopy of fast lithium ions at 0.338 times the speed "
        "of light tested the special-relativistic relation between motion and clock rate.",
    ),
    (
        "10.1103/physrevlett.61.1446", "Wormholes, Time Machines, and the Weak Energy Condition",
        1988, "Physical Review Letters", "A theoretical analysis describes how a traversable wormhole could "
        "allow closed timelike curves if it could be created and maintained, with unresolved energy conditions.",
    ),
    (
        "10.1103/physrevd.46.603", "Chronology protection conjecture", 1992, "Physical Review D",
        "Hawking examines causality violations in a finite spacetime region and argues that stress-energy "
        "backreaction near a chronology horizon could prevent closed timelike curves from forming.",
    ),
    (
        "10.1103/physrevd.53.5496", "Quantum field theory constrains traversable wormhole geometries",
        1996, "Physical Review D", "Quantum bounds on the magnitude and duration of negative energy impose "
        "severe size or length-scale constraints in model static traversable wormholes.",
    ),
)


class _PlainText(HTMLParser):
    _BLOCKS = frozenset({"p", "div", "br", "title", "sec", "li"})
    _HIDDEN = frozenset({"script", "style"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.rsplit(":", 1)[-1]
        if tag in self._HIDDEN:
            self.hidden_depth += 1
        if tag in self._BLOCKS and not self.hidden_depth:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        tag = tag.rsplit(":", 1)[-1]
        if tag in self._HIDDEN and self.hidden_depth:
            self.hidden_depth -= 1
        if tag in self._BLOCKS and not self.hidden_depth:
            self.parts.append(" ")

    def handle_data(self, text):
        if not self.hidden_depth:
            self.parts.append(text)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _plain_text(value, limit):
    if isinstance(value, list):
        value = value[0] if value else ""
    if not isinstance(value, str):
        return ""
    parser = _PlainText()
    try:
        parser.feed(value[: 8 * limit])
        parser.close()
    except AssertionError:
        return ""
    return " ".join(_INVISIBLE.sub(" ", "".join(parser.parts)).split())[:limit].rstrip()


def _doi_id(value):
    if not isinstance(value, str) or len(value) > 600:
        return ""
    value = value.strip()
    if _DOI_PREFIX.match(value):
        value = unquote(_DOI_PREFIX.sub("", value, count=1))
    value = value.lower()
    if _DOI.fullmatch(value):
        _, suffix = value.split("/", 1)
        if suffix not in {".", ".."}:
            return value
    return ""


def _arxiv_identifier(value):
    if not isinstance(value, str) or len(value) > 160:
        return None
    value = value.strip()
    try:
        url = urlsplit(value)
    except ValueError:
        return None
    if url.scheme in {"https", "http"} and url.netloc in {"arxiv.org", "export.arxiv.org"} and url.path.startswith("/abs/"):
        value = url.path.removeprefix("/abs/")
    elif value.lower().startswith("arxiv:"):
        value = value[6:]
    return _ARXIV_ID.fullmatch(value)


def _openalex_identifier(value):
    match = _OPENALEX_ID.fullmatch(value) if isinstance(value, str) else None
    return match[1].upper() if match else ""


def _paper_id(value):
    doi = _doi_id(value)
    arxiv_doi_prefix = "10.48550/arxiv."
    identifier = _arxiv_identifier(doi.removeprefix(arxiv_doi_prefix) if doi.startswith(arxiv_doi_prefix) else value)
    if identifier:
        return f"arxiv:{identifier[1].lower()}"
    if doi:
        return doi
    openalex_id = _openalex_identifier(value)
    return f"openalex:{openalex_id}" if openalex_id else ""


def _paper_url(paper_id, provider, provider_id):
    preprint = _arxiv_identifier(provider_id) if provider == "arXiv" else None
    if preprint:
        return f"https://arxiv.org/abs/{preprint[0]}"
    if paper_id.startswith("arxiv:"):
        return f"https://arxiv.org/abs/{paper_id.removeprefix('arxiv:')}"
    if paper_id.startswith("openalex:"):
        return f"https://openalex.org/{paper_id.removeprefix('openalex:')}"
    prefix, suffix = paper_id.split("/", 1)
    return f"https://doi.org/{prefix}/{quote(suffix, safe='():;')}"


def _record(paper_id, title, year, source, abstract, provider="", provider_id=""):
    record = {
        "id": paper_id,
        "title": title,
        "url": _paper_url(paper_id, provider, provider_id),
        "year": year,
        "source": source,
        "abstract": abstract,
        "score": 0.0,
    }
    if provider:
        record.update(provider=provider, provider_id=provider_id, evidence_kind="abstract" if abstract else "metadata_only")
    return record


def seed_papers():
    """Return a fresh copy of curated primary papers and brief paraphrases."""
    return [_record(*seed) for seed in _SEEDS]


def _publication_year(item):
    for key in ("published", "issued"):
        date = item.get(key)
        if not isinstance(date, dict):
            continue
        dates = date.get("date-parts")
        if isinstance(dates, list) and dates and isinstance(dates[0], list) and dates[0]:
            year = dates[0][0]
            if type(year) is int and 1000 <= year <= 9999:
                return year
    return None


def _from_crossref(item):
    if not isinstance(item, dict):
        return None
    doi = _doi_id(item.get("DOI"))
    title = _plain_text(item.get("title"), _MAX_TITLE_CHARS)
    if not doi or not title:
        return None
    source = _plain_text(item.get("container-title"), 180) or _plain_text(item.get("publisher"), 180)
    abstract = _plain_text(item.get("abstract"), _MAX_ABSTRACT_CHARS)
    return _record(doi, title, _publication_year(item), source or "Crossref", abstract)


def _query_text(query):
    if not isinstance(query, str):
        return ""
    return " ".join(_INVISIBLE.sub(" ", query[: 4 * _MAX_QUERY_CHARS]).split())[:_MAX_QUERY_CHARS]


def _metadata_body(endpoint, params, accept="application/json", api_key=""):
    if endpoint not in _METADATA_ENDPOINTS:
        return None
    headers = {"Accept": accept, "User-Agent": "LocalTimeTravelLab/1.0"}
    if api_key and endpoint == _OPENALEX_ENDPOINT:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(f"{endpoint}?{urlencode(params)}", headers=headers, method="GET")
    try:
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        with opener.open(request, timeout=_NETWORK_TIMEOUT_S) as response:
            final = urlsplit(response.geturl())
            if f"{final.scheme}://{final.netloc}{final.path}" != endpoint:
                return None
            body = response.read(_MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        if endpoint == _OPENALEX_ENDPOINT and error.code in (401, 403, 429):
            _block_openalex(error.code, bool(api_key))
        return None
    except (OSError, HTTPException, ValueError):
        return None
    return body if len(body) <= _MAX_RESPONSE_BYTES else None


_openalex_block = {"until": 0.0, "reason": ""}


def _block_openalex(code, keyed):
    """Stop calling OpenAlex until its daily budget resets at midnight UTC instead of retrying every cycle."""
    tomorrow = (datetime.now(UTC) + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    _openalex_block["until"] = tomorrow.timestamp()
    if code == 429 and not keyed:
        _openalex_block["reason"] = ("OpenAlex's shared free daily budget is used up. Save a free OpenAlex API key "
                                     "in openalex-key.txt in the data folder to search it again.")
    elif code == 429:
        _openalex_block["reason"] = "Your OpenAlex key reached its daily budget. Searches resume after midnight UTC."
    else:
        _openalex_block["reason"] = "OpenAlex rejected the API key. Check openalex-key.txt."


def openalex_status():
    if time.time() < _openalex_block["until"]:
        return {"available": False, "detail": _openalex_block["reason"],
                "until": datetime.fromtimestamp(_openalex_block["until"], UTC).isoformat(timespec="seconds")}
    keyed = bool(os.environ.get("OPENALEX_API_KEY", "").strip())
    return {"available": True, "detail": "Using your OpenAlex API key." if keyed else "Using the shared free budget (no API key)."}


def _metadata_json(endpoint, params, **options):
    body = _metadata_body(endpoint, params, **options)
    if body is not None:
        try:
            value = json.loads(body)
            if isinstance(value, dict):
                return value
        except (ValueError, RecursionError):
            pass
    return {}


def _unique_papers(papers):
    unique = {}
    for record in papers:
        if record:
            existing = unique.get(record["id"])
            if not existing or (not existing["abstract"] and record["abstract"]):
                unique[record["id"]] = record
    return list(unique.values())


def search_papers(query: str, recent: bool = False) -> list[dict]:
    """Fetch one bounded Crossref page by relevance or by recent indexing date."""
    query = _query_text(query)
    if not query:
        return []
    params = {
        "query": query,
        "rows": _MAX_RESULTS,
        "filter": "type:journal-article",
        "select": "DOI,title,container-title,publisher,published,issued,abstract",
    }
    if recent:
        today = datetime.now(UTC).date()
        start = today - timedelta(days=_RECENT_DAYS)
        params["filter"] += f",from-index-date:{start},until-index-date:{today}"
        params.update(sort="indexed", order="desc")
    message = _metadata_json(_CROSSREF_ENDPOINT, params).get("message")
    items = message.get("items") if isinstance(message, dict) else None
    return _unique_papers(map(_from_crossref, items[:_MAX_RESULTS])) if isinstance(items, list) else []


def _from_arxiv(entry):
    identifier = _arxiv_identifier(entry.findtext("atom:id", "", _ARXIV_NAMESPACES))
    title = _plain_text(entry.findtext("atom:title", "", _ARXIV_NAMESPACES), _MAX_TITLE_CHARS)
    if not identifier or not title:
        return None
    published = entry.findtext("atom:published", "", _ARXIV_NAMESPACES)
    year = int(published[:4]) if re.match(r"[0-9]{4}-", published) else None
    abstract = _plain_text(entry.findtext("atom:summary", "", _ARXIV_NAMESPACES), _MAX_ABSTRACT_CHARS)
    doi = _doi_id(entry.findtext("arxiv:doi", "", _ARXIV_NAMESPACES))
    return _record(_paper_id(doi) or f"arxiv:{identifier[1].lower()}", title, year,
                   "arXiv", abstract, "arXiv", identifier[0])


def search_arxiv(query: str, recent: bool = False) -> list[dict]:
    """Fetch one arXiv Atom page by relevance or last updated date."""
    words = [word for word in _WORD.findall(_query_text(query).lower()) if len(word) > 1 and word not in _STOP_WORDS]
    if not words or not _ARXIV_LOCK.acquire(blocking=False):
        return []
    global _arxiv_last_request
    try:
        now = time.monotonic()
        if now - _arxiv_last_request < _ARXIV_MIN_INTERVAL_S:
            return []
        _arxiv_last_request = now
        params = {
            "search_query": " AND ".join(f"all:{word}" for word in words[:12]),
            "start": 0,
            "max_results": _MAX_RESULTS,
            "sortBy": "lastUpdatedDate" if recent else "relevance",
            "sortOrder": "descending",
        }
        body = _metadata_body(_ARXIV_ENDPOINT, params, accept="application/atom+xml")
    finally:
        _ARXIV_LOCK.release()
    if body is None:
        return []
    try:
        xml = body.decode("utf-8-sig")
        if "<!DOCTYPE" in xml:
            return []
        root = ElementTree.fromstring(xml)
    except (ElementTree.ParseError, ValueError):
        return []
    entries = root.findall("atom:entry", _ARXIV_NAMESPACES)
    return _unique_papers(map(_from_arxiv, entries[:_MAX_RESULTS]))


def _openalex_abstract(index):
    if not isinstance(index, dict):
        return ""
    tokens = [""] * 512
    for token, positions in index.items():
        if not token or len(token) > 160 or not isinstance(positions, list):
            continue
        for position in positions[:len(tokens)]:
            if type(position) is int and 0 <= position < len(tokens):
                if tokens[position] and tokens[position] != token:
                    return ""
                tokens[position] = token
    return _plain_text(" ".join(takewhile(bool, tokens)), _MAX_ABSTRACT_CHARS)


def _from_openalex(item):
    if not isinstance(item, dict) or item.get("is_retracted") is True:
        return None
    work_id = _openalex_identifier(item.get("id"))
    title = _plain_text(item.get("display_name") or item.get("title"), _MAX_TITLE_CHARS)
    if not work_id or not title:
        return None
    year = item.get("publication_year")
    year = year if type(year) is int and 1000 <= year <= 9999 else None
    location = item.get("primary_location")
    venue = location.get("source") if isinstance(location, dict) else None
    source = _plain_text(venue.get("display_name"), 180) if isinstance(venue, dict) else ""
    abstract = _openalex_abstract(item.get("abstract_inverted_index"))
    doi = _doi_id(item.get("doi"))
    return _record(_paper_id(doi) or f"openalex:{work_id}", title, year, source or "OpenAlex", abstract,
                   "OpenAlex", work_id)


def _in_publication_window(item, start, end):
    publication_date = item.get("publication_date") if isinstance(item, dict) else None
    return (isinstance(publication_date, str) and len(publication_date) == 10
            and start <= publication_date <= end)


def search_openalex(query: str, recent: bool = False) -> list[dict]:
    """Fetch one OpenAlex works page using public search or an optional configured key."""
    query = _query_text(query)
    if not query or time.time() < _openalex_block["until"]:
        return []
    params = {
        "search": query,
        "per_page": _MAX_RESULTS,
        "filter": "type:article|preprint,is_retracted:false",
        "select": "id,doi,display_name,publication_year,primary_location,abstract_inverted_index,is_retracted",
    }
    if recent:
        params["select"] += ",publication_date"
        params["sort"] = "publication_date:desc,relevance_score:desc"
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    items = _metadata_json(_OPENALEX_ENDPOINT, params, api_key=key).get("results")
    if not isinstance(items, list):
        return []
    items = items[:_MAX_RESULTS]
    if recent:
        today = datetime.now(UTC).date()
        start = (today - timedelta(days=_RECENT_DAYS)).isoformat()
        end = today.isoformat()
        items = [item for item in items if _in_publication_window(item, start, end)]
    return _unique_papers(map(_from_openalex, items))


def _words(text):
    if not isinstance(text, str):
        return []
    words = []
    for word in _WORD.findall(text.casefold()):
        if word in _STOP_WORDS or len(word) <= 1:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        words.append(word)
    return words


def rank_papers(query: str, papers: list[dict], limit: int = 8, *, group_titles: bool = True) -> list[dict]:
    """Retrieve by token overlap, then boost title coverage and exact phrases."""
    query_words = _words(query[:_MAX_QUERY_CHARS]) if isinstance(query, str) else []
    terms = set(query_words)
    if not terms or limit <= 0:
        return []

    candidates = []
    frequency = Counter()
    for paper in papers:
        paper_id = _paper_id(paper.get("id"))
        if not paper_id:
            continue
        title_words = _words(paper.get("title"))
        title_hits = terms.intersection(title_words)
        hits = title_hits | terms.intersection(_words(paper.get("abstract")))
        frequency.update(hits)
        if hits:
            candidates.append((paper_id, paper, title_words, title_hits, hits))

    weights = {term: 1 + math.log((1 + len(papers)) / (1 + frequency[term])) for term in terms}
    ranked = {}
    phrase = " " + " ".join(query_words) + " "
    for paper_id, paper, title_words, title_hits, hits in candidates:
        score = sum(weights[term] for term in sorted(hits))
        score += 2.5 * sum(weights[term] for term in sorted(title_hits))
        score += 1.5 * len(hits) / len(terms)
        if len(query_words) > 1 and phrase in (" " + " ".join(title_words) + " "):
            score += 2
        current = ranked.get(paper_id)
        score = round(score, 4)
        if current and (current["score"], bool(current.get("abstract"))) >= (score, bool(paper.get("abstract"))):
            continue
        record = _record(paper_id, paper.get("title", ""), paper.get("year"), paper.get("source", ""),
                         paper.get("abstract", ""), paper.get("provider", ""), paper.get("provider_id", ""))
        if paper.get("evidence_kind"):
            record["evidence_kind"] = paper["evidence_kind"]
        record["score"] = score
        ranked[paper_id] = record

    ordered = sorted(ranked.values(), key=lambda record: (-record["score"], record["id"]))
    if not group_titles:
        return ordered[:limit]
    seen, selected = set(), []
    for record in ordered:
        title = tuple(_WORD.findall(unescape(record["title"]).casefold()))
        if title and title in seen:
            continue
        seen.add(title)
        selected.append(record)
        if len(selected) == limit:
            break
    return selected

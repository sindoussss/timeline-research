"""Evidence reports: an APA 7 Word document (plus a web copy) explaining one idea and everything the lab checked.

References cannot be made up. The writing model only sees a numbered list of sources and may cite them only as [n].
Every source is first confirmed against its official record (Crossref for DOIs, arXiv for preprints), and the
reference list is built by this code from those records, never written by a model. Citation numbers outside the
list are removed and counted.
"""

import html
import json
import re
import time
import xml.etree.ElementTree as ElementTree
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

AUTO_LEVEL = 4               # Ideas at step 4 or higher get a report automatically.
MAX_SOURCES = 12
USER_AGENT = "LocalTimeTravelLab/1.0 (evidence reports)"
DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)
ARXIV = re.compile(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/[0-9]{7})", re.IGNORECASE)

# Papers behind the lab's own calculators, cited when that calculator tested the idea.
TOOL_REFERENCES = {
    "wormhole_qei": ["10.1103/PhysRevD.53.5496", "10.1103/PhysRevD.51.4277", "10.1119/1.15620"],
    "casimir_throat": ["10.1119/1.15620"],
    "ctc_qubit": ["10.1103/PhysRevD.44.3197"],
    "warp_wall_qei": ["10.1088/0264-9381/14/7/011"],
    "no_signal_qubit": ["10.1007/BF02817189"],
    "wormhole_bit": ["10.1103/PhysRevD.53.5496", "10.1103/PhysRevLett.61.1446"],
    "pctc_bit": ["10.1103/PhysRevLett.106.040403"],
    "gott_strings": ["10.1103/PhysRevLett.66.1126", "10.1103/PhysRevLett.68.263", "10.1103/PhysRevLett.68.267",
                     "10.1051/0004-6361/201321621", "10.1103/PhysRevD.93.123503"],
    "kerr_ctc": ["10.1103/PhysRevD.41.1796", "10.1086/152991", "arxiv:1710.01722"],
    "time_machine_horizon": ["10.1103/PhysRevLett.61.1446", "10.1103/PhysRevD.43.3929", "10.1103/PhysRevD.46.603"],
    "light_sail": ["arxiv:1604.01356"],
    "nonlinear_qm": ["10.1103/PhysRevLett.66.397", "10.1016/0375-9601(90)90786-N","10.1103/PhysRevLett.65.2931", "10.1103/PhysRevLett.64.2599",
                     "10.1103/PhysRevLett.63.1031", "10.1103/PhysRevLett.64.2261"],
    "born_rule": ["10.1088/1367-2630/aa5d98", "10.1126/science.1190545"],
    "new_physics": ["10.1103/PhysRevLett.113.120405", "10.1038/268301a0", "10.1103/PhysRev.140.B788", "10.1103/PhysRevLett.45.2081",
                    "10.1103/PhysRevLett.121.231101", "10.1051/0004-6361/201833718"],
    "new_physics_past": ["10.1103/PhysRevLett.78.5", "10.1103/PhysRevLett.81.4549", "10.1103/PhysRevLett.88.041804",
                         "10.1103/PhysRevD.53.5496"],
}

SECTIONS = ("title", "abstract", "introduction", "method", "results", "discussion", "limitations", "conclusion")
WRITER_SCHEMA = {
    "type": "object",
    "properties": {key: {"type": "string"} for key in SECTIONS},
    "required": list(SECTIONS),
    "additionalProperties": False,
}


class ReportError(Exception):
    pass


# ---------------------------------------------------------------- reference checking

def _get(url, accept="application/json", timeout=20):
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        return response.read(2 * 1024 * 1024)


def identifier(paper_id="", url=""):
    """('doi', '10.x/y') or ('arxiv', '2101.00001') from a stored paper id or link, else None."""
    text = f"{paper_id} {url}"
    if paper_id.startswith("arxiv:"):
        return "arxiv", re.sub(r"v\d+$", "", paper_id.split(":", 1)[1])
    match = ARXIV.search(text)
    if match:
        return "arxiv", re.sub(r"v\d+$", "", match.group(1))
    match = DOI.search(text)
    if match:
        return "doi", match.group(0).rstrip(".,;)").lower()
    return None


def crossref_record(doi):
    """The official Crossref record for a DOI, or None if Crossref does not know it."""
    try:
        message = json.loads(_get("https://api.crossref.org/works/" + quote(doi, safe="/")))["message"]
    except HTTPError as error:
        error.close()
        return None
    except (OSError, HTTPException, ValueError, KeyError):
        return None
    authors = [{"family": a.get("family") or a.get("name", ""), "given": a.get("given", "")}
               for a in message.get("author", []) if a.get("family") or a.get("name")]
    year = None
    for key in ("published-print", "published-online", "issued", "created"):
        parts = (message.get(key) or {}).get("date-parts") or [[None]]
        if parts and parts[0] and parts[0][0]:
            year = parts[0][0]
            break
    title = " ".join((message.get("title") or [""])[0].split())
    if not title:
        return None
    return {"kind": "article", "authors": authors, "year": year, "title": title,
            "journal": (message.get("container-title") or [""])[0], "volume": message.get("volume", ""),
            "issue": message.get("issue", ""), "pages": message.get("page", "") or message.get("article-number", ""),
            "doi": message.get("DOI", doi).lower(), "verified_by": "Crossref"}


def arxiv_record(arxiv_id):
    """The official arXiv record, or None."""
    try:
        body = _get("https://export.arxiv.org/api/query?id_list=" + quote(arxiv_id), accept="application/atom+xml")
        root = ElementTree.fromstring(body)
    except (OSError, HTTPException, ElementTree.ParseError):
        return None
    ns = {"a": "http://www.w3.org/2005/Atom"}
    entry = root.find("a:entry", ns)
    if entry is None or entry.find("a:title", ns) is None or not (entry.findtext("a:id", "", ns) or "").strip():
        return None
    title = " ".join(entry.findtext("a:title", "", ns).split())
    if not title or title.lower() == "error":
        return None
    authors = []
    for author in entry.findall("a:author", ns):
        name = " ".join(author.findtext("a:name", "", ns).split())
        if name:
            *given, family = name.split(" ")
            authors.append({"family": family, "given": " ".join(given)})
    published = entry.findtext("a:published", "", ns)
    return {"kind": "preprint", "authors": authors, "year": int(published[:4]) if published[:4].isdigit() else None,
            "title": title, "arxiv": arxiv_id, "doi": f"10.48550/arXiv.{arxiv_id}", "verified_by": "arXiv"}


def verify(candidates, pause=3.0, limit=MAX_SOURCES):
    """Confirm each (doi|arxiv, id) against its official record. Returns verified records and the rejected ids."""
    verified, rejected, seen = [], [], set()
    last_arxiv = 0.0
    for kind, value in candidates:
        if (kind, value.lower()) in seen or len(verified) >= limit:
            continue
        seen.add((kind, value.lower()))
        if kind == "arxiv":
            wait = pause - (time.monotonic() - last_arxiv)
            if wait > 0:
                time.sleep(wait)     # arXiv asks for a few seconds between requests.
            last_arxiv = time.monotonic()
            record = arxiv_record(value)
        else:
            record = crossref_record(value)
        (verified if record else rejected).append(record or f"{kind}:{value}")
    return verified, rejected


# ---------------------------------------------------------------- APA 7

def _initials(given):
    parts = [part for part in re.split(r"[\s]+", given) if part]
    out = []
    for part in parts:
        pieces = [piece for piece in part.split("-") if piece]
        out.append("-".join(piece[0].upper() + "." for piece in pieces))
    return " ".join(out)


def _author(author):
    initials = _initials(author.get("given", ""))
    return f"{author['family']}, {initials}" if initials else author["family"]


def apa_authors(authors):
    names = [_author(author) for author in authors]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) <= 20:
        return ", ".join(names[:-1]) + ", & " + names[-1]
    return ", ".join(names[:19]) + ", . . . " + names[-1]


def in_text(record):
    families = [author["family"] for author in record["authors"]] or [record["title"].split(":")[0][:40]]
    year = record["year"] or "n.d."
    if len(families) == 1:
        return f"{families[0]}, {year}"
    if len(families) == 2:
        return f"{families[0]} & {families[1]}, {year}"
    return f"{families[0]} et al., {year}"


def apa_reference(record):
    """List of (text, italic) runs for one APA 7 reference entry."""
    year = record["year"] or "n.d."
    authors = apa_authors(record["authors"])
    head = f"{authors} ({year}). " if authors else ""
    title = record["title"].rstrip(".")
    if record["kind"] == "preprint":
        runs = [(head, False), (title, True), (f" (arXiv:{record['arxiv']}). arXiv. https://doi.org/{record['doi']}", False)]
        if not authors:
            runs = [(title, True), (f". ({year}). arXiv. https://doi.org/{record['doi']}", False)]
        return runs
    runs = [(head, False), (f"{title}. ", False)] if authors else [(f"{title}. ({year}). ", False)]
    if record.get("journal"):
        runs.append((record["journal"], True))
        if record.get("volume"):
            runs.append((", ", False))
            runs.append((str(record["volume"]), True))
            if record.get("issue"):
                runs.append((f"({record['issue']})", False))
        if record.get("pages"):
            runs.append((f", {str(record['pages']).replace('-', '–')}", False))  # APA uses an en dash.
        runs.append((". ", False))
    runs.append((f"https://doi.org/{record['doi']}", False))
    return runs


def reference_text(record):
    return "".join(text for text, _ in apa_reference(record))


def resolve_citations(text, sources):
    """Turn [n] citations into APA in-text citations; drop numbers outside the list. Returns (text, used, dropped)."""
    used, dropped = set(), 0

    def replace(match):
        nonlocal dropped
        numbers = [int(n) for n in re.findall(r"\d+", match.group(0))]
        valid = [n for n in numbers if 1 <= n <= len(sources)]
        dropped += len(numbers) - len(valid)
        used.update(valid)
        if not valid:
            return ""
        return "(" + "; ".join(in_text(sources[n - 1]) for n in dict.fromkeys(valid)) + ")"

    text = re.sub(r"\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\]", replace, text)
    text = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text))
    return text.strip(), used, dropped


# ---------------------------------------------------------------- writing

def writer_prompt(case, sources):
    numbered = [{"n": i + 1, "authors": in_text(s).rsplit(",", 1)[0], "year": s["year"], "title": s["title"],
                 "venue": s.get("journal") or ("arXiv preprint" if s["kind"] == "preprint" else "")}
                for i, s in enumerate(sources)]
    return (
        "Write a clear, well-structured research report in the style of an APA 7 student paper about one idea "
        "produced by an AI research lab that studies time travel (lab_record.research_question says which track). The "
        "reader is an intelligent non-scientist, so explain terms plainly, but keep the physics correct.\n"
        "Rules:\n"
        "- Use ONLY the facts in lab_record and the numbered sources. Do not invent results, numbers, people or papers.\n"
        "- Cite sources ONLY as [n] using the numbers given, e.g. [2] or [1, 3]. Never write author names, years, "
        "titles or a reference list yourself; the lab adds the APA citations and references from official records.\n"
        "- Say plainly how far the idea got on the lab's 8-step ladder (lab_record.ladder) and that steps 6 to 8 "
        "(a testable prediction, expert agreement, an experiment) have not been done. Never call it a proof or a "
        "discovery unless the ladder says step 8.\n"
        "- Formal academic tone, past tense for what the lab did, no bullet points, no headings inside sections.\n"
        "Return JSON with these keys: title (at most 15 words), abstract (150 to 250 words, one paragraph), "
        "introduction (2 to 4 paragraphs: the question, the idea, why it matters, with citations), method (what the "
        "lab checked and how: formula check, calculators, paper search, reviewers), results (exactly what each check "
        "found, with the numbers from lab_record), discussion (what the results mean, related work with citations), "
        "limitations (honest weaknesses, including that an AI wrote the idea and the checks are order-of-magnitude), "
        "conclusion (one paragraph). Separate paragraphs with a blank line.\n"
        + json.dumps({"lab_record": case, "sources": numbered}, ensure_ascii=False)
    )


def parse_sections(raw):
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        sections = json.loads(match.group(0) if match else raw)
    except (TypeError, ValueError) as error:
        raise ReportError("The writer returned unreadable text.") from error
    if not isinstance(sections, dict) or any(not isinstance(sections.get(key), str) or not sections[key].strip()
                                             for key in SECTIONS):
        raise ReportError("The writer left a section empty.")
    return {key: sections[key].strip() for key in SECTIONS}


# ---------------------------------------------------------------- documents

def _paragraphs(text):
    return [" ".join(part.split()) for part in re.split(r"\n\s*\n", text) if part.strip()]


def build_docx(path, report):
    """Write an APA 7 student-paper style .docx: title page, abstract, body, references, appendix."""
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    document = Document()
    for section in document.sections:
        section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.line_spacing = 2.0
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.space_before = Pt(0)

    # Page number, top right, on every page.
    header = document.sections[0].header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), tag)
        else:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        run._r.append(element)

    def centered(text, bold=False, before=0):
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(before)
        paragraph.add_run(text).bold = bold
        return paragraph

    def body(text, indent=True):
        paragraph = document.add_paragraph(text)
        if indent:
            paragraph.paragraph_format.first_line_indent = Inches(0.5)
        return paragraph

    def page_break():
        document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # Title page.
    for _ in range(3):
        document.add_paragraph()
    centered(report["title"], bold=True)
    document.add_paragraph()
    centered("TimeLine (automated research system)")
    centered(f"Report written by {report['writer']}; facts, checks and references supplied by the lab")
    centered(report["date"])
    document.add_paragraph()
    status = document.add_paragraph()
    status.alignment = WD_ALIGN_PARAGRAPH.CENTER
    status.add_run("Status: ").bold = True
    status.add_run(report["status_line"])
    page_break()

    centered("Abstract", bold=True)
    body(" ".join(_paragraphs(report["abstract"])), indent=False)
    keywords = document.add_paragraph()
    keywords.paragraph_format.first_line_indent = Inches(0.5)
    keywords.add_run("Keywords: ").italic = True
    keywords.add_run(report["keywords"])
    page_break()

    centered(report["title"], bold=True)
    for paragraph in _paragraphs(report["introduction"]):
        body(paragraph)
    for heading, key in (("Method", "method"), ("Results", "results"), ("Discussion", "discussion"),
                         ("Limitations", "limitations"), ("Conclusion", "conclusion")):
        centered(heading, bold=True)
        for paragraph in _paragraphs(report[key]):
            body(paragraph)

    page_break()
    centered("References", bold=True)
    for record in report["references"]:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.5)
        paragraph.paragraph_format.first_line_indent = Inches(-0.5)
        for text, italic in apa_reference(record):
            paragraph.add_run(text).italic = italic
    if not report["references"]:
        body("No verified sources were cited.", indent=False)

    page_break()
    centered("Appendix", bold=True)
    centered("Lab Records for This Idea", bold=True)
    table = document.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    for label, value in report["appendix"]:
        cells = table.add_row().cells
        cells[0].text, cells[1].text = label, value
        for cell in cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.line_spacing = 1.0
    note = document.add_paragraph()
    note.paragraph_format.space_before = Pt(12)
    note.add_run("Note. ").italic = True
    note.add_run("Every reference was confirmed against its official record (Crossref or arXiv) before this report "
                 f"was written. {report['rejected']} candidate source(s) could not be confirmed and were excluded. "
                 f"{report['dropped']} citation(s) that did not match a confirmed source were removed.")
    document.save(path)


def build_html(path, report):
    esc = html.escape
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
             f"content='width=device-width, initial-scale=1'><title>{esc(report['title'])}</title>"
             "<link rel='stylesheet' href='/report.css'></head><body><main class='paper'>",
             f"<h1>{esc(report['title'])}</h1>",
             f"<p class='byline'>TimeLine (automated research system) · written by {esc(report['writer'])} · {esc(report['date'])}</p>",
             f"<p class='status'><strong>Status:</strong> {esc(report['status_line'])}</p>",
             f"<p><a href='/reports/{esc(Path(report['docx']).name)}'>Download the Word document (.docx)</a></p>",
             "<h2>Abstract</h2>", f"<p>{esc(' '.join(_paragraphs(report['abstract'])))}</p>",
             f"<p><em>Keywords:</em> {esc(report['keywords'])}</p>", "<h2>Introduction</h2>"]
    parts += [f"<p>{esc(p)}</p>" for p in _paragraphs(report["introduction"])]
    for heading, key in (("Method", "method"), ("Results", "results"), ("Discussion", "discussion"),
                         ("Limitations", "limitations"), ("Conclusion", "conclusion")):
        parts.append(f"<h2>{heading}</h2>")
        parts += [f"<p>{esc(p)}</p>" for p in _paragraphs(report[key])]
    parts.append("<h2>References</h2>")
    for record in report["references"]:
        runs = "".join(f"<em>{esc(t)}</em>" if italic else esc(t) for t, italic in apa_reference(record))
        parts.append(f"<p class='ref'>{runs}</p>")
    parts.append("<h2>Appendix: Lab Records for This Idea</h2><table>")
    parts += [f"<tr><th>{esc(label)}</th><td>{esc(value)}</td></tr>" for label, value in report["appendix"]]
    parts.append(f"</table><p class='note'><em>Note.</em> Every reference was confirmed against Crossref or arXiv. "
                 f"{report['rejected']} unconfirmed source(s) were excluded and {report['dropped']} unmatched "
                 "citation(s) were removed.</p></main></body></html>")
    path.write_text("".join(parts), encoding="utf-8")


# ---------------------------------------------------------------- the report store

class Reports:
    def __init__(self, db, lock, directory):
        self.db, self.lock = db, lock
        self.folder = directory / "reports"
        self.status = ""
        with lock, db:
            db.execute("""CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, source TEXT NOT NULL, ref INTEGER NOT NULL,
                title TEXT NOT NULL, level INTEGER NOT NULL, writer TEXT NOT NULL, docx TEXT NOT NULL, html TEXT NOT NULL,
                sources INTEGER NOT NULL, rejected INTEGER NOT NULL, dropped INTEGER NOT NULL)""")
            if "track" not in {row[1] for row in db.execute("PRAGMA table_info(reports)")}:
                db.execute("ALTER TABLE reports ADD COLUMN track TEXT NOT NULL DEFAULT 'past'")
            db.execute("""CREATE TABLE IF NOT EXISTS report_requests (
                source TEXT NOT NULL, ref INTEGER NOT NULL, at TEXT NOT NULL, PRIMARY KEY (source, ref))""")

    def request(self, source, ref, at):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO report_requests VALUES (?,?,?)", (source, ref, at))

    def pending(self):
        with self.lock:
            return [(row[0], row[1]) for row in self.db.execute("SELECT source, ref FROM report_requests ORDER BY at")]

    def done(self, source, ref):
        with self.lock, self.db:
            self.db.execute("DELETE FROM report_requests WHERE source=? AND ref=?", (source, ref))

    def has_report(self, source, ref, level):
        with self.lock:
            row = self.db.execute("SELECT max(level) FROM reports WHERE source=? AND ref=?", (source, ref)).fetchone()
        return row[0] is not None and row[0] >= level

    def list(self, limit=20):
        with self.lock:
            return [dict(row) for row in self.db.execute("SELECT * FROM reports ORDER BY id DESC LIMIT ?", (limit,))]

    def write(self, position, item, teacher_result, judge_result, library, writers, at):
        """Build one report. writers: list of (name, call(prompt) -> raw text). Returns the saved row."""
        entry = item.get("entry") or {}
        result = item.get("idea_result") or {}
        candidates = []
        for tool in (result.get("tool"),):
            candidates += [("arxiv", ref[6:]) if ref.startswith("arxiv:") else ("doi", ref.lower())
                           for ref in TOOL_REFERENCES.get(tool, [])]
        for paper in list(item.get("related") or []) + list(library):
            found = identifier(paper.get("id", ""), paper.get("url", ""))
            if found:
                candidates.append(found)
        for source in (judge_result or {}).get("sources", []):
            found = identifier("", source.get("url", ""))
            if found:
                candidates.append(found)
        sources, rejected = verify(candidates)
        ladder_line = position["status"]
        future = entry.get("track") == "future" or result.get("tool") in ("time_jump_energy", "relativistic_rocket",
                                                                           "light_sail", "black_hole_time")
        case = {
            "research_question": ("How could a person actually be sent years into the future? (Travel into the future "
                                  "is proven by time dilation; the open problem is engineering.)") if future else
                                 "Can a signal or traveller reach its own past?",
            "idea": position["idea"], "rationale": entry.get("rationale"), "formula": position.get("formula"),
            "proposed_by": "the cloud idea scout (gpt-oss-120b)" if position["source"] == "scout" else "the local Qwen3 4B model",
            "formula_check": (result.get("formula") or {}).get("summary"),
            "calculation": result.get("summary") if result.get("tool") else None,
            "calculator": result.get("tool"),
            "teacher_review": {k: (teacher_result or {}).get(k) for k in ("idea_holds", "idea_is_known", "idea_assessment")},
            "gemini_review": {k: (judge_result or {}).get(k) for k in ("idea_holds", "idea_is_known", "reason", "closest_work")}
            if judge_result else None,
            "prior_work_search": item.get("novelty"),
            "ladder": {"step": position["level"], "of": 8, "status": ladder_line},
        }
        prompt = writer_prompt(case, sources)
        sections, writer, errors = None, None, []
        for name, call in writers:
            try:
                sections, writer = parse_sections(call(prompt)), name
                break
            except Exception as error:  # Any writer failure falls through to the next writer.
                errors.append(f"{name}: {error}")
        if not sections:
            raise ReportError("No writer could produce the report. " + " ".join(errors))
        cited, dropped = set(), 0
        for key in SECTIONS[1:]:
            sections[key], used, lost = resolve_citations(sections[key], sources)
            cited |= used
            dropped += lost
        references = sorted((sources[n - 1] for n in cited),
                            key=lambda r: ((r["authors"][0]["family"] if r["authors"] else r["title"]).lower(), r["year"] or 0))
        stamp = datetime.now(UTC)
        stem = f"{position['source']}-{item['id']}-step{position['level']}-{stamp.strftime('%Y%m%d-%H%M%S')}"
        self.folder.mkdir(parents=True, exist_ok=True)
        report = {
            **sections, "writer": writer, "date": stamp.strftime("%B %d, %Y").replace(" 0", " "),
            "status_line": f"Step {position['level']} of 8 on the lab's evidence ladder. " + (
                "This is not a proof or a discovery: a testable prediction, expert review and an experiment have not been done."
                if position["level"] < 8 else "Confirmed by experiment."),
            "keywords": ("time dilation, interstellar propulsion, " if future else "time travel, closed timelike curves, ") + ", ".join(
                filter(None, [result.get("tool", "").replace("_", " ") or None, "AI-assisted research"])),
            "references": references, "rejected": len(rejected), "dropped": dropped,
            "docx": str(self.folder / f"{stem}.docx"),
            "appendix": [
                ("Idea", position["idea"]),
                ("Proposed by", case["proposed_by"]),
                ("Formula", position.get("formula") or "none"),
                ("Formula check", case["formula_check"] or "not run"),
                ("Calculation", f"{result.get('tool')}: {result.get('summary')}" if result.get("tool") else "not run"),
                ("Teacher review (gpt-oss-120b)", json.dumps(case["teacher_review"]) if teacher_result else "not yet"),
                ("Gemini review", json.dumps(case["gemini_review"]) if judge_result else "not configured or not yet"),
                ("Search for earlier work", json.dumps(item.get("novelty")) if item.get("novelty") else "not run"),
                ("Ladder", ladder_line),
                ("Sources confirmed", f"{len(sources)} confirmed, {len(rejected)} excluded"),
            ],
        }
        build_docx(report["docx"], report)
        build_html(self.folder / f"{stem}.html", report)
        with self.lock, self.db:
            row = self.db.execute(
                "INSERT INTO reports(at,source,ref,title,level,writer,docx,html,sources,rejected,dropped,track) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?) RETURNING *",
                (at, position["source"], item["id"], sections["title"][:200], position["level"], writer,
                 f"{stem}.docx", f"{stem}.html", len(references), len(rejected), dropped,
                 "future" if future else "past")).fetchone()
        return dict(row)

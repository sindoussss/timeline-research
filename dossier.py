"""Evidence dossiers: a long write-up of one idea, built chapter by chapter from everything the lab knows about it.

An evidence report (report.py) is one model call and a few pages. A dossier is for an idea that reached step 5,
"might be new", the point where a physicist should read it. It is as long as the evidence supports and no longer:
- The lab first gathers the evidence without any model: the idea, its formula and derivation, every check the lab
  ran, a sweep of the idea's calculator across its input range, the measurement bounds, reviews, the prior-work
  search, the journal entries that later judged the idea, the case-file arguments, and full-text passages from
  established papers. Every reference is confirmed against Crossref or arXiv first, as in report.py.
- Each chapter is then one model call, written one at a time with a pause between them, so the free daily token
  allowance is shared with the journal. A chapter may cite only the numbered, confirmed sources, and is told to
  stop when the evidence runs out rather than pad.
- A model from a different family then reads the whole draft and lists every claim it finds unsupported. Its
  answer is printed in the dossier word for word.
- Tables, the sweep figure and the raw records are added by code, never written by a model.
"""

import base64
import hashlib
import html
import io
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import report

DOSSIER_LEVEL = 5            # Ideas at step 5 get a dossier automatically; any idea on the ladder can be requested.
CHAPTER_GAP = 20 * 60        # Seconds between chapter calls, so the journal keeps its share of the free allowance.
REVIEW_GAP = 5 * 60          # Review parts are small, so they can come closer together.
RETRY_GAP = 60 * 60         # After a failed call (usually a rate limit), wait this long.
MAX_FAILURES = 6             # A dossier that fails this many times in a row is marked failed.
MAX_SOURCES = 25
SWEEP_POINTS = 13

CHAPTERS = (
    ("summary", "Summary for a physicist", (500, 900),
     "State the idea, the question it answers, what the lab checked, what survived, and the ladder step, for a "
     "physicist deciding whether to read on. No citations needed beyond the most important ones."),
    ("background", "Background and earlier work", (1200, 2400),
     "The physics the idea builds on and the earlier work closest to it, from the numbered sources and passages. "
     "Explain each earlier result the idea depends on, what it assumes, and how firmly it is established. End with "
     "what the prior-work search found and how close the closest earlier work is."),
    ("idea", "The idea and its derivation", (900, 1800),
     "State the idea precisely. Walk through the derivation step by step, writing each formula in backticks exactly "
     "as given, say what each step assumes, and say which limit the formula must reduce to and whether the lab "
     "found that it does. Point out any step whose logic the lab could not check."),
    ("method", "How the lab tested it", (800, 1500),
     "Describe each check the lab ran on this idea and why: the units and factor checks, the derivation check, the "
     "calculator and what it computes, the sweep of its input, the measurement bounds if any, the reviewers and the "
     "prior-work search. Be concrete about what each check can and cannot show."),
    ("results", "Results", (1200, 2400),
     "Report every result with its numbers: the calculation, the sweep (describe the trend across the table and "
     "where the verdict changes), the measurement bounds, and each review. Do not interpret beyond the numbers."),
    ("limits", "Known limits and the arguments against", (1000, 2000),
     "Set the idea against the impossibility arguments in the case file that bear on it and against the "
     "measurements. For each, say what the argument proves, what it assumes, and whether this idea breaks that "
     "assumption, keeps it, or does not say. A hopeful reading counts as an error as much as a dismissive one."),
    ("objections", "Objections", (900, 1800),
     "Argue against the idea as a careful referee would, using the reviewers' comments, the later journal "
     "verdicts and the limits above. Give the strongest objections first and say which ones the evidence answers "
     "and which remain open."),
    ("prediction", "A testable prediction and a proposed experiment", (700, 1500),
     "If the evidence supports one, state a prediction that differs from established physics and how it could be "
     "measured, with the numbers the lab computed. Say plainly that step 6 of the ladder needs a person to confirm "
     "the prediction. If the evidence does not support a prediction, say so in a short paragraph and stop."),
    ("limitations", "Limitations and open questions", (600, 1200),
     "Every weakness: order-of-magnitude calculators, first-order bounds, small measurement tables, AI-written "
     "idea and reviews, logic between derivation steps not checked, and anything specific to this idea."),
    ("conclusion", "Conclusion", (300, 600),
     "What is now known about the idea, what is not, and what would move it up the ladder. No discovery claim."),
)

CHAPTER_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "gaps": {"type": "string"}},
    "required": ["text", "gaps"],
    "additionalProperties": False,
}
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["sound", "minor problems", "serious problems"]},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "physics_errors": {"type": "array", "items": {"type": "string"}},
        "overclaiming": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["verdict", "unsupported_claims", "physics_errors", "overclaiming", "summary"],
    "additionalProperties": False,
}


class DossierError(Exception):
    pass


# ---------------------------------------------------------------- evidence the lab gathers itself

def _numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def sweep_inputs(field, center, points=SWEEP_POINTS):
    """Inputs across a calculator's range: logarithmic around the idea's own value when the range spans more than
    two orders of magnitude, linear otherwise. Always includes the idea's own value."""
    low, high = float(field["min"]), float(field["max"])
    if low > 0 and high / low > 100:
        center = min(max(float(center), low), high) if _numeric(center) and center > 0 else math.sqrt(low * high)
        span = min(3.0, math.log10(high / low) / 2)
        # Shift the window so it stays inside the range instead of piling points up at an edge.
        start = min(max(math.log10(center) - span, math.log10(low)), math.log10(high) - 2 * span)
        values = [10 ** (start + 2 * span * i / (points - 1)) for i in range(points)]
        values += [center * factor for factor in (0.5, 0.75, 1, 1.25, 1.5, 2)]   # Detail near the idea itself.
    else:
        values = [low + (high - low) * i / (points - 1) for i in range(points)]
        if _numeric(center):
            values.append(float(center))
    values = sorted({float(f"{min(max(v, low), high):.6g}") for v in values})
    return [v for v in values if low <= v <= high and (v != 0 or low == 0)]


def sweep(tool, knob, center, run, verdict_of):
    """Run the idea's calculator across its input range in the sandbox. Returns rows and the varying columns."""
    import experiments

    field = experiments._TOOLS[tool][3][knob]
    rows = []
    for value in sweep_inputs(field, center):
        outcome = run(tool, {knob: value})
        data = outcome.get("data") or {}
        rows.append({"input": value, "verdict": verdict_of(tool, data) if outcome.get("status") == "pass" else "check failed",
                     **{key: data[key] for key in data if _numeric(data[key]) and key != knob}})
    columns = [key for key in (rows[0] if rows else {}) if key not in ("input", "verdict")
               and len({row.get(key) for row in rows}) > 1][:5]
    return {"tool": tool, "input": knob, "unit": field.get("unit", ""), "own_value": center,
            "columns": columns, "rows": [{k: row.get(k) for k in ("input", "verdict", *columns)} for row in rows]}


def sweep_figure(table):
    """A PNG of the first varying quantity against the input, or None."""
    if not table or not table["columns"]:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    key = table["columns"][0]
    points = [(row["input"], row[key]) for row in table["rows"] if _numeric(row.get(key))]
    if len(points) < 3:
        return None
    xs, ys = zip(*points)
    figure, axis = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    axis.plot(xs, ys, marker="o", color="#222", linewidth=1.2, markersize=3.5)
    if min(xs) > 0 and max(xs) / min(xs) > 100:
        axis.set_xscale("log")
    if min(ys) > 0 and max(ys) / min(ys) > 100:
        axis.set_yscale("log")
    if _numeric(table.get("own_value")):
        axis.axvline(table["own_value"], color="#888", linestyle="--", linewidth=0.9, label="the idea's own input")
        axis.legend(frameon=False, fontsize=8)
    axis.set_xlabel(f"{table['input'].replace('_', ' ')}" + (f" ({table['unit']})" if table["unit"] else ""))
    axis.set_ylabel(key.replace("_", " "))
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    plt.close(figure)
    return buffer.getvalue()


def source_candidates(tool, related, judge_result, passages):
    candidates = []
    for ref in report.TOOL_REFERENCES.get(tool or "", []):
        candidates.append(("arxiv", ref[6:]) if ref.startswith("arxiv:") else ("doi", ref.lower()))
    for paper in passages:
        found = report.identifier(paper.get("paper_id", ""), "")
        if found:
            candidates.append(found)
    for paper in related:
        found = report.identifier(paper.get("id", ""), paper.get("url", ""))
        if found:
            candidates.append(found)
    for source in (judge_result or {}).get("sources", []):
        found = report.identifier("", source.get("url", ""))
        if found:
            candidates.append(found)
    return candidates


def number_passages(passages, sources):
    """Keep only passages whose paper is a confirmed source, labelled with that source's number."""
    index = {}
    for n, record in enumerate(sources, 1):
        index[("doi", record.get("doi", "").lower())] = n
        if record.get("arxiv"):
            index[("arxiv", record["arxiv"])] = n
    out = []
    for passage in passages:
        found = report.identifier(passage.get("paper_id", ""), "")
        if found and (found[0], found[1].lower() if found[0] == "doi" else found[1]) in index:
            n = index[(found[0], found[1].lower() if found[0] == "doi" else found[1])]
            words = passage["text"].split()
            out.append({"source": n, "section": passage.get("section", ""),
                        "text": " ".join(words[:160]) + (" …" if len(words) > 160 else "")})
    return out


# ---------------------------------------------------------------- writing

def chapter_prompt(key, evidence, sources, passages, written):
    title, (low, high), task = next((t, w, d) for k, t, w, d in CHAPTERS if k == key)
    numbered = [{"n": i + 1, "authors": report.in_text(s).rsplit(",", 1)[0], "year": s["year"], "title": s["title"],
                 "venue": s.get("journal") or ("arXiv preprint" if s["kind"] == "preprint" else "")}
                for i, s in enumerate(sources)]
    outline = [{"chapter": t, "status": "written" if k in written else "this one" if k == key else "later",
                "opening": written.get(k, "")[:300]} for k, t, _, _ in CHAPTERS]
    return (
        f"You are writing one chapter of an evidence dossier about a single idea from an AI research lab that "
        f"studies whether travel or signalling to the past is possible, and how to travel to the future. The reader "
        f"is a physicist deciding whether the idea deserves expert attention.\n"
        f"This chapter: \"{title}\". Task: {task}\n"
        f"Length: as long as the evidence supports, between {low} and {high} words. If the evidence runs out sooner, "
        f"stop: a short honest chapter is better than a padded one. Do not repeat what earlier chapters said "
        f"(see outline); refer back to them instead.\n"
        "Rules:\n"
        "- Use ONLY facts in the evidence, the numbered sources and the passages. Never invent a number, result, "
        "person or paper. If something is unknown, say it is unknown.\n"
        "- Cite ONLY as [n] with the given numbers; a passage is cited by its source number. Never put anything "
        "else in square brackets (no [evidence], [judge_review]); refer to the lab's records in words instead. "
        "Never write author names with years, titles or a reference list yourself.\n"
        "- calculated_results, calculator_inputs_used and the sweep are numbers the lab's code computed. Every number "
        "you state about the idea's own case must be one of them, or follow from them by arithmetic you show. Note "
        "which inputs the idea itself chose and which are the calculator's defaults (for example a black-hole mass); "
        "never attribute a default-input result to a different value the idea states.\n"
        "- The reviews (checker_review, judge_review, prior_work_search) are model opinions and can be wrong. If a "
        "review's number disagrees with calculated_results, the calculation stands unless you can show where it "
        "is wrong; say plainly that the review is mistaken and show the arithmetic (check units and definitions, "
        "e.g. a radius in horizon radii versus in GM/c^2). Never repeat a review's number as fact.\n"
        "- Do not state general physics facts that are not in the evidence or a numbered source (for example where "
        "orbits exist or become unstable). If the chapter needs one, say it is outside the lab's evidence.\n"
        "- A passage reports what its authors claim, not settled fact; one paper does not overturn established "
        "results such as no-signalling, quantum energy inequalities or measured time dilation.\n"
        "- Write formulas in backticks exactly as the lab wrote them, e.g. `tau = t*sqrt(1 - v**2/c**2)`.\n"
        "- The idea is at the ladder step given. Never call it a proof or a discovery; steps 6 to 8 need people "
        "and an experiment.\n"
        "- Formal, plain English. Paragraphs separated by a blank line; no headings, no bullet lists, no filler "
        "phrases, no summary of the chapter at its end.\n"
        "Return JSON: text (the chapter), gaps (one sentence: what evidence this chapter lacked, or 'none').\n"
        + json.dumps({"outline": outline, "evidence": evidence, "sources": numbered, "passages": passages},
                     ensure_ascii=False, default=str)
    )


def parse_chapter(raw):
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        data = json.loads(match.group(0) if match else raw)
    except (TypeError, ValueError) as error:
        raise DossierError("The writer returned unreadable text.") from error
    text = data.get("text") if isinstance(data, dict) else None
    if not isinstance(text, str) or len(text.split()) < 60:
        raise DossierError("The writer returned an empty or very short chapter.")
    return {"text": text.strip(), "gaps": str(data.get("gaps", "")).strip()[:400]}


REVIEW_CHARS = 9_000        # Chapter text per review call: the free tier refuses one request for the whole draft.
REVIEW_EVIDENCE_CHARS = 8_000
VERDICT_ORDER = ("sound", "minor problems", "serious problems")


def review_parts(chapters):
    """Chapters grouped so each review call stays under REVIEW_CHARS of text."""
    parts, current, size = [], [], 0
    for key, _, _, _ in CHAPTERS:
        if key not in chapters:
            continue
        length = len(chapters[key]["text"])
        if current and size + length > REVIEW_CHARS:
            parts.append(current)
            current, size = [], 0
        current.append(key)
        size += length
    return parts + ([current] if current else [])


def review_evidence(evidence):
    """The evidence a referee needs, without the long tables: they are printed by code, not claimed by the writer."""
    sweep = evidence.get("sweep") or {}
    # Six significant digits: with four, the reviewer flagged the writer's exact values as "not in the evidence".
    compact = lambda value: float(f"{value:.6g}") if isinstance(value, float) else value
    rows = [{key: compact(value) for key, value in row.items()} for row in sweep.get("rows", [])]
    # Computed numbers first, so they survive the length cut; long free text last.
    short = {"calculated_results": {k: compact(v) for k, v in (evidence.get("calculated_results") or {}).items()},
             "calculator_inputs_used": evidence.get("calculator_inputs_used"),
             "sweep": {"tool": sweep.get("tool"), "input": sweep.get("input"), "rows": rows},
             "later_journal_verdicts": evidence.get("later_journal_verdicts"),
             "case_against": [arg.get("name") for arg in evidence.get("case_against", [])],
             **{key: value for key, value in evidence.items()
                if key not in ("sweep", "related_papers", "case_against", "case_for", "bounds", "calculated_results",
                               "calculator_inputs_used", "later_journal_verdicts", "writer_reasoning")},
             "related_papers": [paper.get("title") for paper in evidence.get("related_papers", [])],
             "writer_reasoning": evidence.get("writer_reasoning")}
    return json.dumps(short, ensure_ascii=False, default=str)[:REVIEW_EVIDENCE_CHARS]


def review_prompt(evidence, chapters, keys=None):
    keys = keys or [key for key, _, _, _ in CHAPTERS if key in chapters]
    body = "\n\n".join(f"## {title}\n{chapters[key]['text']}" for key, title, _, _ in CHAPTERS if key in keys)
    return (
        "You are an independent referee. Below is the lab's evidence about one idea, then part of a dossier another "
        "model wrote from it. Check this part against the evidence and against established physics. List every claim "
        "that the evidence does not support, every physics error, and every place it claims more than the ladder "
        "step allows. Quote or closely paraphrase the sentence each time. Do not list style issues. If you find "
        "nothing in a category, return an empty list.\n"
        "calculated_results, calculator_inputs_used and the sweep rows are computed by the lab's code and are part of "
        "the evidence: a dossier that reports them is not fabricating. Reviews quoted in the evidence are model "
        "opinions and can be wrong. Before you call a number an error, recompute it and show the arithmetic in the "
        "finding (check units and definitions, e.g. a radius in horizon radii versus in GM/c^2).\n"
        "Return JSON: verdict (sound | minor problems | serious problems), unsupported_claims, physics_errors, "
        "overclaiming (lists of strings), summary (two or three sentences).\n"
        + review_evidence(evidence) + "\n\nDOSSIER (part):\n" + body[:REVIEW_CHARS + 2000]
    )


def merge_reviews(parts):
    """One verdict from the parts: the worst verdict, every finding, and the part summaries."""
    merged = {"verdict": max((part["verdict"] for part in parts), key=VERDICT_ORDER.index),
              "summary": " ".join(f"Part {n}: {part['summary']}" for n, part in enumerate(parts, 1)
                                  if part.get("summary"))[:3000]}
    for key in ("unsupported_claims", "physics_errors", "overclaiming"):
        merged[key] = [item for part in parts for item in part.get(key, [])][:40]
    return merged


def parse_review(raw):
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        data = json.loads(match.group(0) if match else raw)
    except (TypeError, ValueError) as error:
        raise DossierError("The reviewer returned unreadable text.") from error
    if not isinstance(data, dict) or data.get("verdict") not in ("sound", "minor problems", "serious problems"):
        raise DossierError("The reviewer gave no verdict.")
    clean = lambda items: [str(item)[:600] for item in items if str(item).strip()][:30] if isinstance(items, list) else []
    return {"verdict": data["verdict"], "unsupported_claims": clean(data.get("unsupported_claims")),
            "physics_errors": clean(data.get("physics_errors")), "overclaiming": clean(data.get("overclaiming")),
            "summary": str(data.get("summary", ""))[:1200]}


# ---------------------------------------------------------------- documents

def _paragraphs(text):
    return [" ".join(part.split()) for part in re.split(r"\n\s*\n", text) if part.strip()]


def _inline_html(text):
    """Escape, then show `formula` spans as code."""
    escaped = html.escape(text)
    return re.sub(r"`([^`]{1,400})`", r"<code>\1</code>", escaped)


def _fmt(value):
    if _numeric(value):
        return f"{value:.4g}" if abs(value) < 1e5 and (value == 0 or abs(value) >= 1e-3) else f"{value:.3e}"
    return str(value)


def appendix_rows(evidence):
    """(label, value) pairs of the lab's raw records, written by code."""
    rows = [("Idea", evidence["idea"]), ("Track", evidence["track"]), ("Proposed by", evidence["proposed_by"]),
            ("Formula", evidence.get("formula") or "none"), ("Derivation given", evidence.get("derivation") or "none"),
            ("Limit given", evidence.get("limit") or "none"),
            ("Formula check", evidence.get("formula_check") or "not run"),
            ("Derivation check", evidence.get("derivation_check") or "not run"),
            ("Calculation", evidence.get("calculation") or "not run"),
            ("Ladder", evidence["ladder"]["status"])]
    for key, label in (("checker_review", "Checker review"), ("judge_review", "Judge review"),
                       ("prior_work_search", "Search for earlier work")):
        if evidence.get(key):
            rows.append((label, json.dumps(evidence[key], ensure_ascii=False, default=str)))
    for later in evidence.get("later_journal_verdicts", []):
        rows.append((f"Journal entry #{later['entry']}", f"{later['verdict']}: {later['learned']}"))
    return rows


MATHJAX_URL = "https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.min.js"
MATHJAX_CONFIG = r"window.MathJax={tex:{inlineMath:[['\\(','\\)']],displayMath:[['\\[','\\]']]}};"
# The dashboard serves pages with a strict policy. A dossier page needs its own inline style, its embedded figure,
# MathJax from cdnjs, and exactly one inline script: the MathJax settings above, allowed by its hash.
PAGE_POLICY = ("default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
               f"script-src https://cdnjs.cloudflare.com 'sha256-"
               f"{base64.b64encode(hashlib.sha256(MATHJAX_CONFIG.encode()).digest()).decode()}'; "
               "font-src https://cdnjs.cloudflare.com data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")

STYLE = """
body{margin:0;background:#f6f4ef;color:#1c1b19;font:16px/1.62 Georgia,"Times New Roman",serif}
main{max-width:46rem;margin:0 auto;padding:3rem 1.25rem 5rem;background:#fff}
h1{font-size:1.9rem;line-height:1.25;margin:0 0 .6rem}
h2{font-size:1.3rem;margin:2.6rem 0 .8rem;border-top:1px solid #d9d4c7;padding-top:1.4rem}
h3{font-size:1.05rem;margin:1.6rem 0 .5rem}
p{margin:0 0 1rem;text-align:justify;hyphens:auto}
code{font:.88em/1.4 Consolas,"Courier New",monospace;background:#f1eee6;padding:.05em .3em;border-radius:3px}
.meta{color:#555;font-size:.92rem}.status{border-left:3px solid #1c1b19;padding:.3rem 0 .3rem .9rem;margin:1.2rem 0}
.toc ol{padding-left:1.2rem}.toc li{margin:.15rem 0}
table{border-collapse:collapse;width:100%;font:13px/1.4 "Segoe UI",Arial,sans-serif;margin:.6rem 0 1.4rem}
th,td{border-bottom:1px solid #e2ddd1;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{border-bottom:1.5px solid #1c1b19}td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.records td:first-child{width:11rem;font-weight:600}figure{margin:1rem 0 1.6rem}figure img{width:100%}
figcaption{font-size:.9rem;color:#444}.ref{padding-left:2rem;text-indent:-2rem;margin-bottom:.5rem}
.review li{margin-bottom:.4rem}.gaps{font-size:.9rem;color:#555;font-style:italic}
@media print{body{background:#fff}main{padding:0}}
"""


def build_html(path, doc):
    esc = html.escape
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
           f"content='width=device-width, initial-scale=1'><title>{esc(doc['title'])}</title><style>{STYLE}</style>"
           f"<script>{MATHJAX_CONFIG}</script><script async src='{MATHJAX_URL}'></script>"
           f"</head><body><main>",
           f"<h1>{esc(doc['title'])}</h1>",
           f"<p class='meta'>Evidence dossier · TimeLine (automated research system) · chapters written by "
           f"{esc(doc['writer'])}, reviewed by {esc(doc['reviewer'])} · {esc(doc['date'])} · about "
           f"{doc['words']:,} words</p>",
           f"<p class='status'><strong>Status:</strong> {esc(doc['status_line'])}</p>",
           f"<p class='meta'><a href='/dossiers/{esc(Path(doc['docx']).name)}'>Download the Word document (.docx)</a></p>",
           "<nav class='toc'><h2>Contents</h2><ol>"]
    out += [f"<li><a href='#{key}'>{esc(title)}</a></li>" for key, title in doc["toc"]]
    out.append("</ol></nav>")
    for number, (key, title, chapter) in enumerate(doc["chapters"], 1):
        out.append(f"<h2 id='{key}'>{number}. {esc(title)}</h2>")
        out += [f"<p>{_inline_html(p)}</p>" for p in _paragraphs(chapter["text"])]
        if key == "results" and doc.get("sweep"):
            out.append(_sweep_html(doc))
        if chapter.get("gaps") and chapter["gaps"].lower() not in ("none", "none."):
            out.append(f"<p class='gaps'>Evidence this chapter lacked: {esc(chapter['gaps'])}</p>")
    review = doc["review"]
    out.append(f"<h2 id='review'>{len(doc['chapters']) + 1}. Independent review of this dossier</h2>")
    out.append(f"<p>{esc(doc['reviewer'])} read the draft against the lab's evidence. Its verdict, printed as given: "
               f"<strong>{esc(review['verdict'])}</strong>. {esc(review['summary'])}</p>")
    for label, key in (("Claims the evidence does not support", "unsupported_claims"), ("Physics errors", "physics_errors"),
                       ("Claims beyond the ladder step", "overclaiming")):
        items = review.get(key) or []
        out.append(f"<h3>{label}</h3>" + ("<ul class='review'>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>"
                                         if items else "<p>None listed.</p>"))
    out.append("<h2 id='references'>References</h2>")
    for record in doc["references"]:
        runs = "".join(f"<em>{esc(t)}</em>" if italic else esc(t) for t, italic in report.apa_reference(record))
        out.append(f"<p class='ref'>{runs}</p>")
    if not doc["references"]:
        out.append("<p>No confirmed source was cited.</p>")
    out.append("<h2 id='appendix'>Appendix A. The lab's records for this idea</h2><table class='records'>")
    out += [f"<tr><td>{esc(label)}</td><td>{_inline_html(str(value))}</td></tr>" for label, value in doc["appendix"]]
    out.append("</table>")
    if doc.get("bounds"):
        out.append("<h2 id='bounds'>Appendix B. Measurements that bound the idea</h2>" + _bounds_html(doc["bounds"]))
    out.append(f"<p class='meta'><em>Note.</em> Every reference was confirmed against Crossref or arXiv before "
               f"writing. {doc['rejected']} candidate source(s) could not be confirmed and were left out, and "
               f"{doc['dropped']} citation(s) that matched no confirmed source were removed. Tables, the figure and "
               f"the appendices were produced by the lab's code, not by a model.</p></main></body></html>")
    Path(path).write_text("".join(out), encoding="utf-8")


def _sweep_html(doc):
    table = doc["sweep"]
    esc = html.escape
    parts = []
    if doc.get("figure"):
        parts.append(f"<figure><img alt='Sweep of {esc(table['tool'])}' src='data:image/png;base64,"
                     f"{base64.b64encode(doc['figure']).decode()}'><figcaption>Figure 1. {esc(table['tool'])} across "
                     f"its input range; the dashed line marks the idea's own input. Computed by the lab.</figcaption></figure>")
    head = "".join(f"<th>{esc(c.replace('_', ' '))}</th>" for c in ("input", "verdict", *table["columns"]))
    body = "".join("<tr>" + "".join(f"<td class='n'>{esc(_fmt(row.get(c)))}</td>" if c != "verdict"
                                    else f"<td>{esc(str(row.get(c)))}</td>" for c in ("input", "verdict", *table["columns"]))
                   + "</tr>" for row in table["rows"])
    parts.append(f"<p class='meta'>Table 1. {esc(table['tool'])}, input {esc(table['input'].replace('_', ' '))}"
                 f"{' (' + esc(table['unit']) + ')' if table['unit'] else ''}, computed in the sandbox.</p>"
                 f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
    return "".join(parts)


def _bounds_html(bounds):
    esc = html.escape
    rows = "".join(f"<tr><td>{esc(str(b.get('experiment', '')))}</td><td>{esc(str(b.get('citation', '')))}</td>"
                   f"<td class='n'>{esc(_fmt(b.get('precision')))}</td><td class='n'>{esc(_fmt(b.get('k_limit')) if b.get('k_limit') is not None else '–')}</td></tr>"
                   for b in bounds)
    return ("<table><thead><tr><th>Measurement</th><th>Source</th><th>Precision</th><th>Largest |k| allowed</th></tr>"
            f"</thead><tbody>{rows}</tbody></table>")


def build_docx(path, doc):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.shared import Inches, Pt

    document = Document()
    for section in document.sections:
        section.top_margin = section.bottom_margin = Inches(1)
        section.left_margin = section.right_margin = Inches(1.1)
    normal = document.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(11.5)
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(6)

    def page_break():
        document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def paragraph(text):
        p = document.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for i, piece in enumerate(re.split(r"`([^`]{1,400})`", text)):
            run = p.add_run(piece)
            if i % 2:
                run.font.name, run.font.size = "Consolas", Pt(10)
        return p

    def table(header, rows):
        t = document.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        for cell, text in zip(t.rows[0].cells, header):
            cell.text = text
            cell.paragraphs[0].runs[0].bold = True
        for row in rows:
            for cell, text in zip(t.add_row().cells, row):
                cell.text = str(text)
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing = 1.0
                    for run in p.runs:
                        run.font.size = Pt(9)

    for _ in range(4):
        document.add_paragraph()
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(doc["title"])
    run.bold, run.font.size = True, Pt(18)
    for line in ("Evidence dossier", "TimeLine (automated research system)",
                 f"Chapters written by {doc['writer']}; reviewed by {doc['reviewer']}", doc["date"]):
        p = document.add_paragraph(line)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Status: ").bold = True
    p.add_run(doc["status_line"])
    page_break()
    document.add_heading("Contents", level=1)
    for number, (_, chapter_title) in enumerate(doc["toc"], 1):
        document.add_paragraph(f"{number}. {chapter_title}")
    for number, (key, chapter_title, chapter) in enumerate(doc["chapters"], 1):
        page_break()
        document.add_heading(f"{number}. {chapter_title}", level=1)
        for text in _paragraphs(chapter["text"]):
            paragraph(text)
        if key == "results" and doc.get("sweep"):
            sweep_table = doc["sweep"]
            if doc.get("figure"):
                document.add_picture(io.BytesIO(doc["figure"]), width=Inches(6))
                document.add_paragraph(f"Figure 1. {sweep_table['tool']} across its input range; the dashed line marks "
                                       "the idea's own input. Computed by the lab.").runs[0].italic = True
            columns = ("input", "verdict", *sweep_table["columns"])
            table([c.replace("_", " ") for c in columns],
                  [[_fmt(row.get(c)) if c != "verdict" else row.get(c) for c in columns] for row in sweep_table["rows"]])
        if chapter.get("gaps") and chapter["gaps"].lower() not in ("none", "none."):
            document.add_paragraph(f"Evidence this chapter lacked: {chapter['gaps']}").runs[0].italic = True
    page_break()
    review = doc["review"]
    document.add_heading(f"{len(doc['chapters']) + 1}. Independent review of this dossier", level=1)
    paragraph(f"{doc['reviewer']} read the draft against the lab's evidence. Its verdict, printed as given: "
              f"{review['verdict']}. {review['summary']}")
    for label, key in (("Claims the evidence does not support", "unsupported_claims"), ("Physics errors", "physics_errors"),
                       ("Claims beyond the ladder step", "overclaiming")):
        document.add_heading(label, level=2)
        for item in review.get(key) or ["None listed."]:
            document.add_paragraph(item, style="List Bullet")
    page_break()
    document.add_heading("References", level=1)
    for record in doc["references"]:
        p = document.add_paragraph()
        p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.5), Inches(-0.5)
        for text, italic in report.apa_reference(record):
            p.add_run(text).italic = italic
    page_break()
    document.add_heading("Appendix A. The lab's records for this idea", level=1)
    table(["Record", "Value"], doc["appendix"])
    if doc.get("bounds"):
        document.add_heading("Appendix B. Measurements that bound the idea", level=1)
        table(["Measurement", "Source", "Precision", "Largest |k| allowed"],
              [[b.get("experiment", ""), b.get("citation", ""), _fmt(b.get("precision")),
                _fmt(b.get("k_limit")) if b.get("k_limit") is not None else "–"] for b in doc["bounds"]])
    note = document.add_paragraph()
    note.add_run("Note. ").italic = True
    note.add_run(f"Every reference was confirmed against Crossref or arXiv before writing. {doc['rejected']} candidate "
                 f"source(s) could not be confirmed and were left out, and {doc['dropped']} unmatched citation(s) were "
                 "removed. Tables, the figure and the appendices were produced by the lab's code, not by a model.")
    document.save(path)


# ---------------------------------------------------------------- the store

class Dossiers:
    """One row per dossier. Evidence is gathered once; chapters are added one per step; the review and the
    documents come last. State survives restarts, so a dossier written over several hours resumes where it was."""

    def __init__(self, db, lock, directory):
        self.db, self.lock = db, lock
        self.folder = Path(directory) / "dossiers"
        self.status = ""
        with lock, db:
            db.execute("""CREATE TABLE IF NOT EXISTS dossiers (
                id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, source TEXT NOT NULL, ref INTEGER NOT NULL,
                level INTEGER NOT NULL, track TEXT NOT NULL, state TEXT NOT NULL, title TEXT NOT NULL DEFAULT '',
                evidence TEXT NOT NULL, chapters TEXT NOT NULL DEFAULT '{}', review TEXT, writer TEXT NOT NULL DEFAULT '',
                failures INTEGER NOT NULL DEFAULT 0, words INTEGER NOT NULL DEFAULT 0, html TEXT, docx TEXT,
                finished TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS dossier_requests (
                source TEXT NOT NULL, ref INTEGER NOT NULL, at TEXT NOT NULL, PRIMARY KEY (source, ref))""")

    def request(self, source, ref, at):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO dossier_requests VALUES (?,?,?)", (source, ref, at))

    def pending(self):
        with self.lock:
            return [(row[0], row[1]) for row in self.db.execute("SELECT source, ref FROM dossier_requests ORDER BY at")]

    def drop_request(self, source, ref):
        with self.lock, self.db:
            self.db.execute("DELETE FROM dossier_requests WHERE source=? AND ref=?", (source, ref))

    def has(self, source, ref):
        with self.lock:
            # A failed dossier, or one replaced by a rewrite, does not block a new one.
            return self.db.execute("SELECT 1 FROM dossiers WHERE source=? AND ref=? AND state NOT IN ('failed', 'superseded')",
                                   (source, ref)).fetchone() is not None

    def supersede(self, source, ref):
        """Keep the finished dossier for comparison, and let the idea get a new one."""
        with self.lock, self.db:
            return self.db.execute("UPDATE dossiers SET state='superseded' WHERE source=? AND ref=? AND state='done'",
                                   (source, ref)).rowcount

    def unfinished(self):
        with self.lock:
            row = self.db.execute("SELECT * FROM dossiers WHERE state='writing' ORDER BY id LIMIT 1").fetchone()
        return dict(row) if row else None

    def list(self, limit=20):
        with self.lock:
            rows = [dict(row) for row in self.db.execute(
                "SELECT id, at, source, ref, level, track, state, title, words, html, docx, finished, writer, "
                "chapters FROM dossiers ORDER BY id DESC LIMIT ?", (limit,))]
        for row in rows:
            row["chapters_done"] = len(json.loads(row.pop("chapters") or "{}"))
            row["chapters_total"] = len(CHAPTERS)
        return rows

    def start(self, source, ref, level, track, evidence, at):
        with self.lock, self.db:
            row = self.db.execute("INSERT INTO dossiers(at, source, ref, level, track, state, evidence) "
                                  "VALUES (?,?,?,?,?, 'writing', ?) RETURNING id",
                                  (at, source, ref, level, track, json.dumps(evidence, default=str))).fetchone()
            self.db.execute("DELETE FROM dossier_requests WHERE source=? AND ref=?", (source, ref))
        return row[0]

    def _save(self, dossier_id, **fields):
        with self.lock, self.db:
            self.db.execute(f"UPDATE dossiers SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?",
                            (*fields.values(), dossier_id))

    def failed_once(self, row):
        failures = row["failures"] + 1
        self._save(row["id"], failures=failures, state="failed" if failures >= MAX_FAILURES else "writing")
        return failures >= MAX_FAILURES

    def advance(self, row, write, review, writer_name, reviewer_name):
        """Do the next piece of work on one dossier: a chapter, the review, or the documents.
        write(prompt) and review(prompt) return raw model text. Returns a short description of what was done."""
        evidence = json.loads(row["evidence"])
        chapters = json.loads(row["chapters"] or "{}")
        sources = evidence.pop("_sources", [])
        passages = evidence.pop("_passages", [])
        todo = [key for key, _, _, _ in CHAPTERS if key not in chapters]
        if todo:
            key = todo[0]
            written = {k: v["text"] for k, v in chapters.items()}
            chapter = parse_chapter(write(chapter_prompt(key, evidence, sources, passages, written)))
            chapters[key] = chapter
            self._save(row["id"], chapters=json.dumps(chapters), failures=0, writer=writer_name,
                       words=sum(len(c["text"].split()) for c in chapters.values()))
            title = next(t for k, t, _, _ in CHAPTERS if k == key)
            return f"chapter {len(chapters)} of {len(CHAPTERS)} ({title}, {len(chapter['text'].split()):,} words)"
        state = json.loads(row["review"]) if row.get("review") else {"parts": []}
        if "verdict" not in state:
            groups = review_parts(chapters)
            done = state.get("parts", [])
            result = parse_review(review(review_prompt(evidence, chapters, groups[len(done)])))
            done = done + [result]
            if len(done) < len(groups):
                self._save(row["id"], review=json.dumps({"parts": done}), failures=0)
                return f"review part {len(done)} of {len(groups)} ({result['verdict']})"
            merged = merge_reviews(done)
            self._save(row["id"], review=json.dumps({**merged, "model": reviewer_name, "parts": len(done)}), failures=0)
            return f"the independent review ({merged['verdict']}, read in {len(done)} parts)"
        return self._finish(row, evidence, chapters, sources)

    def _finish(self, row, evidence, chapters, sources):
        review = json.loads(row["review"])
        cited, dropped = set(), 0
        resolved = {}
        for key, chapter in chapters.items():
            # Labels a model put in brackets instead of a source number ([evidence], [judge_review]) are dropped.
            text = re.sub(r"\s*\[(?!\s*\d)[^\[\]]{1,40}\]", "", chapter["text"])
            text, used, lost = report.resolve_citations(text, sources)
            resolved[key] = {**chapter, "text": text}
            cited |= used
            dropped += lost
        references = sorted((sources[n - 1] for n in cited),
                            key=lambda r: ((r["authors"][0]["family"] if r["authors"] else r["title"]).lower(), r["year"] or 0))
        words = sum(len(c["text"].split()) for c in resolved.values())
        title = evidence.get("title") or f"Evidence dossier: {evidence['idea'][:90]}"
        stamp = datetime.now(UTC)
        stem = f"dossier-{row['source']}-{row['ref']}-{stamp.strftime('%Y%m%d-%H%M%S')}"
        self.folder.mkdir(parents=True, exist_ok=True)
        figure = sweep_figure(evidence.get("sweep"))
        doc = {
            "title": title, "writer": row["writer"] or "the cloud writer", "reviewer": review.get("model", "the checker"),
            "date": stamp.strftime("%B %d, %Y").replace(" 0", " "), "words": words,
            "status_line": (f"Step {row['level']} of 8 on the lab's evidence ladder. This is not a proof or a discovery: "
                            "a testable prediction checked by a person, expert review and an experiment have not been done."),
            "toc": [(key, t) for key, t, _, _ in CHAPTERS] + [("review", "Independent review of this dossier")],
            "chapters": [(key, t, resolved[key]) for key, t, _, _ in CHAPTERS],
            "review": review, "references": references, "rejected": evidence.get("rejected_sources", 0),
            "dropped": dropped, "appendix": appendix_rows(evidence), "sweep": evidence.get("sweep"),
            "figure": figure, "bounds": evidence.get("bounds"), "docx": str(self.folder / f"{stem}.docx"),
        }
        build_docx(doc["docx"], doc)
        build_html(self.folder / f"{stem}.html", doc)
        self._save(row["id"], state="done", title=title[:200], words=words, html=f"{stem}.html", docx=f"{stem}.docx",
                   finished=stamp.isoformat(timespec="seconds"))
        return f"the documents ({words:,} words, {len(references)} confirmed references)"

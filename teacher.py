"""Teacher check: a larger cloud model on Groq grades a sample of the local Qwen's work.

Opt-in. Nothing is sent unless groq-key.txt exists in the data directory (one key per line;
later lines are fallbacks). Each check sends one public paper abstract or one journal entry
with its activity summary. Corrections become worked examples in Qwen's prompts and are
appended to teacher-examples.jsonl for a possible later fine-tune.
"""

import json
import re
import sqlite3
import time
from datetime import UTC, datetime
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import research

ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"          # The cloud writer: journal entries, scout ideas, fixes.
# The teacher must not share the writer's blind spots, so it checks with a model from another family:
# gpt-oss-120b (OpenAI) writes, Qwen3.8 27B (Alibaba) checks it; gpt-oss checks the local Qwen's work.
INDEPENDENT_MODEL = "qwen/qwen3.8-27b"
STRICT_MODELS = frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b"})
INTERVAL = 15 * 60          # One check every 15 minutes, about 96 short requests a day.
ERROR_BACKOFF = 15 * 60
TIMEOUT_S = 60
MAX_RESPONSE_BYTES = 256 * 1024
KEY_PATTERN = re.compile(r"[A-Za-z0-9_-]{20,200}")
MODEL_PATTERN = re.compile(r"[A-Za-z0-9._/-]{3,100}")

LEDGER_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["agree", "disagree"]},
        "mechanism": {"type": "string", "enum": list(research.MECHANISMS)},
        "requires": {"type": "string"},
        "blocker": {"type": "string", "enum": list(research.BLOCKERS)},
        "stance": {"type": "string", "enum": list(research.STANCES)},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "mechanism", "requires", "blocker", "stance", "reason"],
    "additionalProperties": False,
}
JOURNAL_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["agree", "disagree"]},
        "physics_errors": {"type": "string"},
        "idea_assessment": {"type": "string"},
        "advice": {"type": "string"},
        "idea_holds": {"type": "string", "enum": ["yes", "no", "no idea"]},
        "idea_is_known": {"type": "string", "enum": ["well known", "probably known", "possibly new", "no idea"]},
        "citations": {"type": "string", "enum": ["supported", "partly supported", "not supported", "none cited"]},
    },
    "required": ["verdict", "physics_errors", "idea_assessment", "advice", "idea_holds", "idea_is_known", "citations"],
    "additionalProperties": False,
}
SYSTEM = ("You are a careful theoretical physicist checking the work of a small local model in a research lab. "
          "Judge only against the data provided and established physics. Be brief and specific. Return JSON only.")


class TeacherError(Exception):
    def __init__(self, message, *, retry_after=ERROR_BACKOFF, rotate=False):
        super().__init__(message)
        self.retry_after = retry_after
        self.rotate = rotate


def _short(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def ledger_request(paper, proposal):
    student = {key: proposal[key] for key in ("mechanism", "requires", "blocker", "stance")}
    return (
        "A small model classified this paper for a map of proposals for travel or signalling into the past. "
        "Check its classification against the abstract. verdict is agree if every field is acceptable. "
        "Always return your own best classification in the other fields, and a one-sentence reason. "
        "requires is a short phrase of at most 12 words.\n"
        + json.dumps({"title": paper["title"][:300], "year": paper.get("year"), "abstract": paper["abstract"][:1500],
                      "allowed": {"mechanism": research.MECHANISMS, "blocker": research.BLOCKERS,
                                  "stance": research.STANCES},
                      "small_model_answer": student}, ensure_ascii=False)
    )


def journal_request(item):
    return (
        "An AI model wrote this research-journal entry from the lab activity data shown. Check it strictly. "
        "verdict is agree if its physics and maths are correct and its claims follow from the data. "
        "physics_errors: the specific errors, or 'none'. idea_assessment: one or two sentences on whether the "
        "unverified idea is consistent with known physics and whether its test would really rule it out. "
        "advice: one concrete sentence the writer should apply in its next entry. If the entry has an "
        "idea_formula, judge whether its physics reasoning holds, not just its units. "
        "idea_holds: yes if the unverified idea is consistent with established physics and the lab checks, no if it "
        "is not, 'no idea' if the entry has no idea. idea_is_known: whether that idea is already well known, "
        "probably known, possibly new in the physics literature, or 'no idea'. Be strict: say possibly new only "
        "if you cannot name prior work. citations: the entry cites paper passages as [P1], [P2], given in "
        "activity_data.evidence_passages. Read each cited passage: supported if every citation says what the entry "
        "claims, partly supported if some do not, not supported if most do not, none cited if there are none. A "
        "citation that does not support its claim is a physics error, so name it there and verdict is disagree. "
        "If activity_data has case_item_this_hour, the entry judges one argument that travel to the past is "
        "impossible: check that it states what the argument proves and its assumptions correctly, and that its "
        "nogo_verdict follows; an unjustified verdict either way (holds or has a loophole) is a physics error.\n"
        + json.dumps({"activity_data": item["context"], "entry": item["entry"],
                      "lab_checks_of_the_idea": item.get("idea_result")}, ensure_ascii=False)
    )


def scout_request(item):
    return (
        "Another AI (the lab's idea scout) proposed this idea. Judge it independently and strictly against "
        "established physics and the lab's own checks. verdict is agree if the idea is consistent with known physics. "
        "physics_errors: the specific errors, or 'none'. idea_assessment: one or two sentences on the idea's main "
        "weakness and whether its test would really rule it out. advice: one sentence for the scout's next idea. "
        "idea_holds: yes or no. idea_is_known: well known, probably known or possibly new; say possibly new only if "
        "you cannot name prior work. citations: none cited.\n"
        + json.dumps({"idea": item["entry"], "lab_checks_of_the_idea": item.get("idea_result")}, ensure_ascii=False)
    )


def parse_ledger(raw):
    try:
        answer = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise TeacherError("The teacher returned unreadable JSON.") from error
    if not isinstance(answer, dict) or answer.get("verdict") not in ("agree", "disagree"):
        raise TeacherError("The teacher returned an incomplete check.")
    try:
        corrected = research.parse_ledger(json.dumps(
            {"mechanism": answer.get("mechanism"), "requires": _short(answer.get("requires", ""), 140),
             "blocker": answer.get("blocker"), "stance": answer.get("stance")}))
    except ValueError as error:
        raise TeacherError("The teacher returned an incomplete check.") from error
    return {"verdict": answer["verdict"], "reason": _short(answer.get("reason", ""), 400), "corrected": corrected}


def parse_journal(raw):
    try:
        answer = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise TeacherError("The teacher returned unreadable JSON.") from error
    if not isinstance(answer, dict) or answer.get("verdict") not in ("agree", "disagree") or \
            not all(isinstance(answer.get(key), str) and answer[key].strip() for key in ("physics_errors", "idea_assessment", "advice")):
        raise TeacherError("The teacher returned an incomplete check.")
    holds = answer.get("idea_holds") if answer.get("idea_holds") in ("yes", "no", "no idea") else "no idea"
    known = answer.get("idea_is_known") if answer.get("idea_is_known") in (
        "well known", "probably known", "possibly new", "no idea") else "no idea"
    citations = answer.get("citations") if answer.get("citations") in (
        "supported", "partly supported", "not supported", "none cited") else "none cited"
    return {"verdict": answer["verdict"], "physics_errors": _short(answer["physics_errors"], 500),
            "idea_assessment": _short(answer["idea_assessment"], 500), "advice": _short(answer["advice"], 300),
            "idea_holds": holds, "idea_is_known": known, "citations": citations}


def call_groq(key, model, prompt, schema, name, max_tokens=2000):
    body = {"model": model, "temperature": 0.2, "max_completion_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    if model in STRICT_MODELS:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}
        body["reasoning_effort"] = "medium"
    else:
        if model.startswith("qwen/"):
            body["reasoning_format"] = "hidden"   # Keep the model's thinking out of the JSON answer.
        body["response_format"] = {"type": "json_object"}
        body["messages"][1]["content"] += "\nReturn a JSON object matching this schema: " + json.dumps(schema)
    request = Request(ENDPOINT, data=json.dumps(body).encode("utf-8"), method="POST",
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                               "User-Agent": "LocalTimeTravelLab/1.0"})
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=TIMEOUT_S) as response:
            payload = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        error.close()
        if error.code == 429:
            try:
                wait = int(float(error.headers.get("retry-after", "")))
            except ValueError:
                wait = ERROR_BACKOFF
            raise TeacherError("This Groq key reached its rate limit.", retry_after=max(60, wait), rotate=True) from error
        if error.code in (401, 403):
            raise TeacherError("Groq rejected this API key.", retry_after=6 * 60 * 60, rotate=True) from error
        raise TeacherError(f"Groq returned HTTP {error.code}.") from error
    except (OSError, HTTPException, ValueError) as error:
        raise TeacherError("Groq could not be reached.") from error
    if len(payload) > MAX_RESPONSE_BYTES:
        raise TeacherError("Groq returned an oversized response.")
    try:
        return json.loads(payload)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise TeacherError("Groq returned an unexpected response.") from error


class Teacher:
    def __init__(self, db, lock, directory, research_store=None):
        self.db, self.lock, self.directory = db, lock, directory
        self.research_store = research_store  # When set, the teacher's disagreements correct the map.
        self.keys, self.model = self._load_config()
        self.checker_model = self._load_checker()
        self.key_blocked = [0.0] * len(self.keys)
        self.status = "" if self.keys else "Add groq-key.txt to the data folder to turn on the teacher check."
        with lock, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS teacher_checks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, kind TEXT NOT NULL, ref TEXT NOT NULL,
                    verdict TEXT NOT NULL, result TEXT NOT NULL, model TEXT NOT NULL, UNIQUE(kind, ref)
                );
            """)
            row = db.execute("SELECT value FROM settings WHERE key='teacher_after'").fetchone()
        self.after = float(json.loads(row[0])) if row else 0.0
        self.last_kind = None

    def _load_checker(self):
        """The independent teacher model (groq-teacher-model.txt overrides the default)."""
        try:
            candidate = (self.directory / "groq-teacher-model.txt").read_text(encoding="utf-8").strip()
            if MODEL_PATTERN.fullmatch(candidate):
                return candidate
        except (OSError, UnicodeDecodeError):
            pass
        return INDEPENDENT_MODEL

    def checker_for(self, written_by):
        """A model from a different family than whoever wrote the work being checked."""
        family = lambda model: str(model or "").split("/")[0].casefold() or "qwen-local"
        if family(written_by) in ("qwen", "qwen-local", "unknown"):
            return self.model if family(self.model) != "qwen" else self.checker_model
        return self.checker_model if family(self.checker_model) != family(written_by) else self.model

    def _load_config(self):
        keys, model = [], DEFAULT_MODEL
        try:
            for line in (self.directory / "groq-key.txt").read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if KEY_PATTERN.fullmatch(line) and line not in keys:
                    keys.append(line)
        except (OSError, UnicodeDecodeError):
            pass
        try:
            candidate = (self.directory / "groq-model.txt").read_text(encoding="utf-8").strip()
            if MODEL_PATTERN.fullmatch(candidate):
                model = candidate
        except (OSError, UnicodeDecodeError):
            pass
        return keys, model

    @property
    def enabled(self):
        return bool(self.keys)

    def due(self):
        return self.enabled and time.time() >= self.after

    def _set_after(self, when):
        self.after = when
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO settings VALUES ('teacher_after', ?)", (json.dumps(when),))

    def _next_item(self):
        """Scout ideas first (rare, and the ladder waits on them), then alternate ledger and journal entries."""
        with self.lock:
            try:
                idea = self.db.execute(
                    "SELECT * FROM scout_ideas WHERE idea_result IS NOT NULL AND CAST(id AS TEXT) NOT IN "
                    "(SELECT ref FROM teacher_checks WHERE kind='scout') ORDER BY id DESC LIMIT 1").fetchone()
            except sqlite3.OperationalError:
                idea = None
        if idea:
            return "scout", idea
        with self.lock:
            proposal = self.db.execute(
                "SELECT p.*, papers.json AS paper FROM proposals p JOIN papers ON papers.id=p.paper_id "
                "WHERE p.status='classified' AND p.paper_id NOT IN (SELECT ref FROM teacher_checks WHERE kind='ledger') "
                "ORDER BY p.at DESC LIMIT 1").fetchone()
            journal = self.db.execute(
                "SELECT * FROM journal WHERE CAST(id AS TEXT) NOT IN (SELECT ref FROM teacher_checks WHERE kind='journal') "
                "ORDER BY id DESC LIMIT 1").fetchone()
        options = []
        if proposal:
            options.append(("ledger", proposal))
        if journal:
            options.append(("journal", journal))
        if len(options) == 2 and options[0][0] == self.last_kind:
            options.reverse()
        return options[0] if options else (None, None)

    def _call(self, prompt, schema, name, max_tokens=None, model=None):
        """Try each key in order, skipping keys that are resting after a rate limit or rejection.

        model: the model to ask; the writer (self.model) by default."""
        extra = {"max_tokens": max_tokens} if max_tokens else {}
        last_error = None
        for index, key in enumerate(self.keys):
            if time.time() < self.key_blocked[index]:
                continue
            try:
                return call_groq(key, model or self.model, prompt, schema, name, **extra), index
            except TeacherError as error:
                if not error.rotate:
                    raise
                self.key_blocked[index] = time.time() + error.retry_after
                last_error = error
        soonest = min(self.key_blocked) - time.time()
        raise TeacherError(
            ("All Groq keys are resting. " + (str(last_error) if last_error else "")).strip(),
            retry_after=max(60, soonest))

    def step(self, at):
        """Run one check if one is due. Returns a short event message, or None if there was nothing to do."""
        if not self.due():
            return None
        kind, row = self._next_item()
        if not kind:
            self._set_after(time.time() + INTERVAL)
            return None
        try:
            if kind == "ledger":
                paper = json.loads(row["paper"])
                prompt = ledger_request(paper, dict(row))
                checker = self.checker_for("qwen-local")          # The map is classified by the local Qwen.
                raw, key_index = self._call(prompt, LEDGER_SCHEMA, "ledger_check", model=checker)
                result = parse_ledger(raw)
                student = {key: row[key] for key in ("mechanism", "requires", "blocker", "stance")}
                ref, input_text = row["paper_id"], research.ledger_prompt(paper)
                label = f"\"{row['title'][:80]}\""
            elif kind == "scout":
                item = {"entry": json.loads(row["entry"]),
                        "idea_result": json.loads(row["idea_result"]) if row["idea_result"] else None}
                checker = self.checker_for(self.model)            # Scout ideas come from the cloud writer.
                raw, key_index = self._call(scout_request(item), JOURNAL_SCHEMA, "scout_check", model=checker)
                result = parse_journal(raw)
                student, ref, input_text = item["entry"], str(row["id"]), scout_request(item)
                label = f"scout idea #{row['id']}"
            else:
                item = {"context": json.loads(row["context"]), "entry": json.loads(row["entry"]),
                        "idea_result": json.loads(row["idea_result"]) if row["idea_result"] else None}
                prompt = journal_request(item)
                checker = self.checker_for(item["context"].get("written_by") or "qwen-local")
                raw, key_index = self._call(prompt, JOURNAL_SCHEMA, "journal_check", model=checker)
                result = parse_journal(raw)
                student, ref, input_text = item["entry"], str(row["id"]), research.journal_prompt(item["context"])
                label = f"journal entry #{row['id']}"
        except TeacherError as error:
            self.status = str(error)
            self._set_after(time.time() + error.retry_after)
            return f"Teacher check paused: {error}"
        self.last_kind = kind
        self.status = f"Last check used key {key_index + 1} of {len(self.keys)}."
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO teacher_checks(at,kind,ref,verdict,result,model) VALUES (?,?,?,?,?,?)",
                            (at, kind, ref, result["verdict"], json.dumps(result), checker))
        self._append_example({"at": at, "kind": kind, "model": checker, "input": input_text,
                              "student": student, "teacher": result})
        if kind == "journal" and self.research_store is not None and result.get("advice"):
            self.research_store.add_memory("advice", result["advice"], f"teacher on journal entry #{ref}", at)
        if kind == "ledger" and result["verdict"] == "disagree" and self.research_store is not None:
            self.research_store.apply_correction(ref, result["corrected"], checker, at)
            label += " and corrected the map"

        self._set_after(time.time() + INTERVAL)
        who = "the scout" if kind == "scout" else "Qwen"
        return f"Teacher ({checker}) {result['verdict']}s with {who} on {label}."

    def _append_example(self, record):
        try:
            with (self.directory / "teacher-examples.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # Feeding corrections back to Qwen

    def ledger_examples(self, limit=3):
        """Recent corrected classifications, as worked examples for Qwen's ledger prompt."""
        with self.lock:
            rows = self.db.execute(
                "SELECT t.result, papers.json FROM teacher_checks t JOIN papers ON papers.id=t.ref "
                "WHERE t.kind='ledger' AND t.verdict='disagree' ORDER BY t.id DESC LIMIT ?", (limit,)).fetchall()
        examples = []
        for result, paper in rows:
            paper = json.loads(paper)
            examples.append({"title": paper["title"][:120], "abstract": paper.get("abstract", "")[:220],
                             "answer": json.loads(result)["corrected"]})
        return examples

    def journal_results(self, kind="journal"):
        """The teacher's checks of one kind (journal or scout), keyed by entry id."""
        with self.lock:
            rows = self.db.execute("SELECT ref, result FROM teacher_checks WHERE kind=?", (kind,)).fetchall()
        return {int(ref): json.loads(result) for ref, result in rows if str(ref).isdigit()}

    def journal_feedback(self):
        with self.lock:
            row = self.db.execute("SELECT result FROM teacher_checks WHERE kind='journal' ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return None
        result = json.loads(row[0])
        return {"verdict": result["verdict"], "errors": result["physics_errors"][:220], "advice": result["advice"][:220]}

    def summary(self):
        with self.lock:
            rows = self.db.execute("SELECT * FROM teacher_checks ORDER BY id DESC LIMIT 200").fetchall()
        agreement = {}
        for kind in ("ledger", "journal"):
            verdicts = [row["verdict"] for row in rows if row["kind"] == kind]
            recent = verdicts[:20]
            agreement[kind] = {"checks": len(verdicts),
                               "agree_rate": round(recent.count("agree") / len(recent), 2) if recent else None}
        next_at = datetime.fromtimestamp(self.after, UTC).isoformat(timespec="seconds") if self.after > time.time() else None
        return {"enabled": self.enabled, "model": f"{self.model} writes · {self.checker_model} checks",
                "writer": self.model, "checker": self.checker_model, "keys": len(self.keys), "status": self.status,
                "next_check": next_at, "agreement": agreement,
                "recent": [{**{key: row[key] for key in ("id", "at", "kind", "ref", "verdict", "model")},
                            "result": json.loads(row["result"])} for row in rows[:8]]}

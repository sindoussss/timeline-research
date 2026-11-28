"""The Gemini judge: an independent second opinion, with Google Search, for ideas that reach step 3.

Opt-in: nothing is sent unless gemini-key.txt exists in the data folder. Only ideas that survived the lab's
own checks (step 3 or higher on the ladder) are sent, so it runs a handful of times a week.
"""

import json
import re
import time
from datetime import UTC, datetime
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

DEFAULT_MODEL = "gemini-3.5-flash-lite"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MIN_GAP = 10 * 60
TIMEOUT_S = 90
KEY_PATTERN = re.compile(r"[A-Za-z0-9._-]{20,200}")  # Newer keys can contain dots (AQ.…).
MODEL_PATTERN = re.compile(r"[a-z0-9][a-z0-9.-]{2,60}")
HOLDS = ("yes", "no")
KNOWN = ("well known", "probably known", "possibly new")


class JudgeError(Exception):
    def __init__(self, message, retry_after=15 * 60, quota=False):
        super().__init__(message)
        self.retry_after = retry_after
        self.quota = quota


# What success means on each track, so a future-travel idea is not judged as a failed trip to the past.
TRACK_GOALS = {
    "past": "This idea is on the past track: its goal is to get a single bit received before it was sent. A "
            "simulation or model of a time loop does not count as actual backward transfer.",
    "future": "This idea is on the future track: its goal is to send a person or a probe years into the future, "
              "which time dilation already allows; judge whether this way of doing it is physically sound and "
              "buildable.",
    "new physics": "This idea is on the new-physics track: it proposes a change to a known law that must agree with "
                   "real measurements; judge whether the change is consistent and testable.",
}


def judge_prompt(position, item, teacher_result, related=(), search=True):
    entry = item.get("entry") or {}
    track = position.get("track") or "past"
    case = {
        "idea": position["idea"], "formula": position.get("formula"), "rationale": entry.get("rationale"),
        "lab_checks": item.get("idea_result"),
        "other_reviewer": {key: (teacher_result or {}).get(key) for key in ("idea_holds", "idea_is_known", "idea_assessment")},
        "related_papers_found_by_the_lab": list(related)[:8],
    }
    how = ("Use Google Search to look for prior work on this specific idea, and also use the related papers."
           if search else "Use the related papers found by the lab and your own knowledge to look for prior work.")
    return (
        "You are an independent referee for a small AI research lab. " + TRACK_GOALS.get(track, TRACK_GOALS["past"])
        + " Judge the idea against that goal and strictly against established physics. " + how + " "
        "Another AI reviewer's view is included; reach your own conclusion.\n"
        "Reply with ONLY a JSON object with these keys: "
        '"idea_holds": "yes" or "no" (is it consistent with established physics and the lab checks?), '
        '"idea_is_known": "well known", "probably known" or "possibly new" (say possibly new only if your search finds '
        'no prior work on this specific idea), "closest_work": the closest prior paper or result in one line, '
        '"reason": one or two plain sentences a non-scientist can follow.\n'
        + json.dumps(case, ensure_ascii=False)
    )


def parse_reply(payload):
    """Extract the JSON verdict and the web sources Gemini cited."""
    try:
        candidate = payload["candidates"][0]
        text = "".join(part.get("text", "") for part in candidate["content"]["parts"])
    except (KeyError, IndexError, TypeError) as error:
        raise JudgeError("Gemini returned an unexpected response.") from error
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else None
    except ValueError:
        verdict = None
    if not isinstance(verdict, dict) or verdict.get("idea_holds") not in HOLDS or verdict.get("idea_is_known") not in KNOWN:
        raise JudgeError("Gemini's answer was not a complete verdict.")
    chunks = (candidate.get("groundingMetadata") or {}).get("groundingChunks") or []
    sources = []
    for chunk in chunks:
        web = chunk.get("web") or {}
        if str(web.get("uri", "")).startswith("https://") and web.get("title"):
            sources.append({"title": str(web["title"])[:160], "url": web["uri"]})
    clip = lambda value, limit: " ".join(str(value or "").split())[:limit]
    return {"idea_holds": verdict["idea_holds"], "idea_is_known": verdict["idea_is_known"],
            "closest_work": clip(verdict.get("closest_work"), 240), "reason": clip(verdict.get("reason"), 400),
            "sources": sources[:6], "searched": bool(chunks)}


class Judge:
    def __init__(self, db, lock, directory):
        self.db, self.lock, self.directory = db, lock, directory
        self.key, self.model = self._load_config()
        self.status = "" if self.key else "Add gemini-key.txt to the data folder to turn on the Gemini judge."
        self.search_available = None
        with lock, db:
            db.execute("""CREATE TABLE IF NOT EXISTS judge_checks (
                source TEXT NOT NULL, ref INTEGER NOT NULL, at TEXT NOT NULL, model TEXT NOT NULL, result TEXT NOT NULL,
                PRIMARY KEY (source, ref))""")
            row = db.execute("SELECT value FROM settings WHERE key='judge_after'").fetchone()
        self.after = float(json.loads(row[0])) if row else 0.0

    def _load_config(self):
        key, model = None, DEFAULT_MODEL
        try:
            for line in (self.directory / "gemini-key.txt").read_text(encoding="utf-8").splitlines():
                if KEY_PATTERN.fullmatch(line.strip()):
                    key = line.strip()
                    break
        except (OSError, UnicodeDecodeError):
            pass
        try:
            candidate = (self.directory / "gemini-model.txt").read_text(encoding="utf-8").strip()
            if MODEL_PATTERN.fullmatch(candidate):
                model = candidate
        except (OSError, UnicodeDecodeError):
            pass
        return key, model

    @property
    def enabled(self):
        return bool(self.key)

    def due(self):
        return self.enabled and time.time() >= self.after

    def _set_after(self, when):
        self.after = when
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO settings VALUES ('judge_after', ?)", (json.dumps(when),))

    def results(self):
        with self.lock:
            rows = self.db.execute("SELECT source, ref, result FROM judge_checks").fetchall()
        return {(source, int(ref)): json.loads(result) for source, ref, result in rows}

    def _call(self, prompt, search=True):
        body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.2}}
        if search:
            body["tools"] = [{"google_search": {}}]
        request = Request(ENDPOINT.format(model=self.model), data=json.dumps(body).encode("utf-8"), method="POST",
                          headers={"x-goog-api-key": self.key, "Content-Type": "application/json",
                                   "User-Agent": "LocalTimeTravelLab/1.0"})
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=TIMEOUT_S) as response:
                payload = response.read(512 * 1024 + 1)
        except HTTPError as error:
            error.close()
            if error.code == 429:
                raise JudgeError("Gemini's free allowance is used up for now.", 60 * 60, quota=True) from error
            if error.code in (400, 401, 403):
                raise JudgeError(f"Gemini rejected the request (HTTP {error.code}). Check gemini-key.txt and "
                                 "gemini-model.txt.", 6 * 60 * 60) from error
            raise JudgeError(f"Gemini returned HTTP {error.code}.") from error
        except (OSError, HTTPException, ValueError) as error:
            raise JudgeError("Gemini could not be reached.") from error
        try:
            return json.loads(payload)
        except ValueError as error:
            raise JudgeError("Gemini returned an unreadable response.") from error

    def judge(self, source, position, item, teacher_result, at, related=()):
        """Judge one idea. Returns the saved verdict, or an error message string.

        Tries Google Search first; when the plan has no search quota, judges without it using the lab's papers.
        """
        try:
            try:
                verdict = parse_reply(self._call(judge_prompt(position, item, teacher_result, related, True), True))
                self.search_available = True
            except JudgeError as error:
                if not error.quota:
                    raise
                verdict = parse_reply(self._call(judge_prompt(position, item, teacher_result, related, False), False))
                self.search_available = False
        except JudgeError as error:
            self.status = f"Gemini judge paused: {error}"
            self._set_after(time.time() + error.retry_after)
            return str(error)
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO judge_checks VALUES (?,?,?,?,?)",
                            (source, item["id"], at, self.model, json.dumps(verdict)))
        self.status = f"Last verdict at {at[11:16]} UTC" + (
            "." if self.search_available else ", without Google Search (not included on this key's plan).")
        self._set_after(time.time() + MIN_GAP)
        return verdict

    def idle(self):
        self._set_after(time.time() + MIN_GAP)

    def summary(self):
        next_at = datetime.fromtimestamp(self.after, UTC).isoformat(timespec="seconds") if self.after > time.time() else None
        return {"enabled": self.enabled, "model": self.model, "status": self.status, "next_check": next_at,
                "google_search": self.search_available,
                "verdicts": len(self.results())}

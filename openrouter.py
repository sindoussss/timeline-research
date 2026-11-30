"""OpenRouter's free models do the small jobs the local Qwen did, with Qwen as the fallback.

Paper classification, calculation reviews and the backup journal go to one free OpenRouter model first. When the
free daily allowance runs out, the key is missing, or a request fails, the lab carries on with the local Qwen exactly
as before. Free accounts get about 50 requests a day and 20 a minute; the lab counts its own requests (reset at
midnight UTC), keeps a few back for the journal, and pauses after any refusal.

The key goes in openrouter-key.txt in the data folder (never committed). openrouter-model.txt overrides the model.
Prompts carry only public paper text and the lab's own research data. Free model hosts may log requests.
"""
import json
import re
import threading
import time
from datetime import UTC, datetime
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
KEY_PATTERN = re.compile(r"sk-or-[A-Za-z0-9_-]{20,200}")
MODEL_PATTERN = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?::free)?")
DAILY_LIMIT = 48          # A little under the free 50, so a stray request does not cause refusals.
JOURNAL_RESERVE = 6       # Requests kept for the journal; other jobs stop before using them.
MIN_GAP = 5               # Seconds between requests (the free limit is 20 a minute).
ERROR_BACKOFF = 15 * 60
TIMEOUT_S = 90
MAX_RESPONSE_BYTES = 512 * 1024
SYSTEM = "Answer with one JSON object only, matching the schema given. No other text."


class OpenRouterError(Exception):
    pass


def next_midnight_utc(now=None):
    now = now or time.time()
    return (int(now) // 86400 + 1) * 86400


class OpenRouter:
    def __init__(self, directory, read, write):
        """read(name, default) and write(**values) persist the day's request count in the lab's settings."""
        self.directory, self._read, self._write = directory, read, write
        self.key = self._text("openrouter-key.txt", KEY_PATTERN)
        self.model = self._text("openrouter-model.txt", MODEL_PATTERN) or DEFAULT_MODEL
        self.lock = threading.Lock()
        self.blocked_until = 0.0
        self.last_call = 0.0
        self.status = "" if self.key else "Add openrouter-key.txt to the data folder to use OpenRouter."

    def _text(self, name, pattern):
        try:
            lines = (self.directory / name).read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError):
            return None
        return next((line.strip() for line in lines if pattern.fullmatch(line.strip())), None)

    def used_today(self):
        record = self._read("openrouter_day", None) or {}
        return record.get("count", 0) if record.get("day") == datetime.now(UTC).date().isoformat() else 0

    def available(self, journal=False):
        limit = DAILY_LIMIT if journal else DAILY_LIMIT - JOURNAL_RESERVE
        return bool(self.key) and time.time() >= self.blocked_until and self.used_today() < limit

    def _count(self):
        self._write(openrouter_day={"day": datetime.now(UTC).date().isoformat(), "count": self.used_today() + 1})

    def call(self, prompt, schema, max_tokens=1200):
        """One request. Returns the model's text; raises OpenRouterError and pauses itself on any failure."""
        with self.lock:
            wait = self.last_call + MIN_GAP - time.time()
            if wait > 0:
                time.sleep(min(wait, MIN_GAP))
            self.last_call = time.time()
            self._count()
            body = {"model": self.model, "temperature": 0.2, "max_tokens": max_tokens,
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": prompt + "\nReturn a JSON object matching this schema: "
                                                             + json.dumps(schema)}],
                    "response_format": {"type": "json_object"},
                    # The free reasoning model otherwise spent every token thinking and returned no answer.
                    "reasoning": {"enabled": False}}
            try:
                payload = self._post(body)
                text = json.loads(payload)["choices"][0]["message"]["content"]
                match = re.search(r"\{.*\}", text or "", re.DOTALL)
                if not match:
                    raise ValueError("no JSON")
            except HTTPError as error:
                error.close()
                if error.code in (402, 429):
                    # The daily allowance (or the account's credit) is used up, or the model is overloaded.
                    daily = self.used_today() >= DAILY_LIMIT - JOURNAL_RESERVE
                    self.blocked_until = next_midnight_utc() if daily or error.code == 402 else time.time() + ERROR_BACKOFF
                    raise self._fail("its free limit is used up" if daily else "it is rate-limited") from None
                if error.code in (401, 403):
                    self.blocked_until = time.time() + 6 * 60 * 60
                    raise self._fail("it rejected the API key") from None
                self.blocked_until = time.time() + ERROR_BACKOFF
                raise self._fail(f"it returned HTTP {error.code}") from None
            except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError):
                self.blocked_until = time.time() + ERROR_BACKOFF
                raise self._fail("it could not be reached or answered without usable JSON") from None
            self.status = f"{self.used_today()} of {DAILY_LIMIT} free requests used today."
            return match.group(0)

    def _fail(self, reason):
        self.status = f"OpenRouter paused: {reason}. The local Qwen takes over."
        return OpenRouterError(self.status)

    def _post(self, body):
        request = Request(ENDPOINT, data=json.dumps(body).encode("utf-8"), method="POST",
                          headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                                   "User-Agent": "LocalTimeTravelLab/1.0"})
        with build_opener(ProxyHandler({})).open(request, timeout=TIMEOUT_S) as response:
            payload = response.read(MAX_RESPONSE_BYTES + 1)
        if len(payload) > MAX_RESPONSE_BYTES:
            raise ValueError("oversized response")
        return payload

    def summary(self):
        return {"enabled": bool(self.key), "model": self.model, "used_today": self.used_today(),
                "daily_limit": DAILY_LIMIT, "status": self.status}

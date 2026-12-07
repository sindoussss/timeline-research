import argparse
import ctypes
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import ablation
import dossier
import judge
import ladder
import precheck
import reliability_bench
import report
import training
import learning
import openrouter
import research
import scout
import teacher
from workflow import TOPICS, followup_cases, verify_case


ROOT = Path(__file__).resolve().parent
CPU_LIMIT = 45
RETRY_DELAY = 60
RESOURCE_RECHECK_SECONDS = 5
REVIEW_COOLDOWN = 120
REVIEW_BUDGET = 60
REVIEW_ACTIVE_CPU_LIMIT = 65
REVIEW_GPU_RESUME_LIMIT = 75
REVIEW_GPU_STOP_LIMIT = 90
REVIEW_CPU_SAMPLE_SECONDS = 2
REVIEW_GPU_SAMPLE_SECONDS = 0.6
THERMAL_COOLDOWN = 60 * 60
CACHE_MAX_AGE = 7 * 24 * 60 * 60  # Rerun a cached calculation for real at least weekly.
CPU_HEAT_LIMIT = 85    # '% Performance Limit' below this means Windows is slowing the CPU.
CPU_HEAT_SAMPLES = 3   # Consecutive low readings before a hold, so a short dip does not pause work.
CPU_HEAT_RESUME = 95
CPU_COOLDOWN = 15 * 60
GPU_FAILURES_BEFORE_SKIP = 2
GPU_SKIP_SECONDS = 30 * 60
WORKER_ERROR_PAUSE = 2 * 60   # After an unexpected error the research thread waits, then carries on.
CYCLE_INTERVAL = 60  # Seconds between scheduled cycles, so paper sites get at most one search set a minute.
THERMAL_HOLD = "Research is cooling down. The dashboard remains available."
FOCUS = {
    "title": "Is travel to the past possible? Proving it either way, with evidence.",
    "summary": "Nobody has proved that travel or signalling to the past is impossible, and nobody has shown that it "
               "is possible. The lab builds the case both ways: every argument that it is impossible is examined "
               "for what it really proves and which assumption it rests on, and every route that might allow it, "
               "down to a single bit sent back a fraction of a second, is tested against known physics. We hope it "
               "is possible, so the lab looks hardest for loopholes, and it reports plainly when one fails. Travel "
               "into the future (already proven by time dilation) and changes to known laws are side tracks that "
               "feed the same question.",
}


def timestamp(value=None):
    return datetime.fromtimestamp(time.time() if value is None else value, timezone.utc).isoformat(timespec="seconds")


def notebook_text(value):
    return re.sub(r"([\\`*_\[\]{}<>#|!~])", r"\\\1", " ".join(str(value).split()))


def notebook_source(source):
    title = notebook_text(source.get("title", "Paper"))
    url = source.get("url", "")
    parts = urlsplit(url)
    if parts.scheme == "https" and parts.netloc in ("doi.org", "arxiv.org", "openalex.org") and not re.search(r"[\s<>]", url):
        return f"[{title}](<{url}>)"
    return title


def on_ac_power():
    if sys.platform != "win32":
        return None
    status = ctypes.create_string_buffer(12)
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    return {0: False, 1: True}.get(status.raw[0])


def cpu_counters():
    if sys.platform != "win32":
        return None
    idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    return idle.value, kernel.value + user.value


class _PdhValue(ctypes.Structure):
    _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_double)]


class CpuLimitCounter:
    """Windows reports '% Performance Limit' below 100 when firmware holds the CPU back, mostly for heat."""

    PATH = "\\Processor Information(_Total)\\% Performance Limit"

    def __init__(self):
        self.query = self.counter = None
        if sys.platform != "win32":
            return
        try:
            pdh = ctypes.windll.pdh
            query, counter = ctypes.c_void_p(), ctypes.c_void_p()
            if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)) != 0:
                return
            if pdh.PdhAddEnglishCounterW(query, self.PATH, None, ctypes.byref(counter)) != 0:
                pdh.PdhCloseQuery(query)
                return
            pdh.PdhCollectQueryData(query)
            self.pdh, self.query, self.counter = pdh, query, counter
        except (OSError, AttributeError):
            self.query = None

    def read(self):
        if self.query is None:
            return None
        value = _PdhValue()
        if (self.pdh.PdhCollectQueryData(self.query) != 0
                or self.pdh.PdhGetFormattedCounterValue(self.counter, 0x200, None, ctypes.byref(value)) != 0):
            return None
        return round(value.value) if 0 <= value.value <= 200 else None

    def close(self):
        if self.query is not None:
            self.pdh.PdhCloseQuery(self.query)
            self.query = None


ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def set_keep_awake(on):
    """Ask Windows not to sleep while the calling thread holds the request (the screen may still turn off)."""
    if sys.platform != "win32":
        return False
    try:
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags)))
    except (OSError, AttributeError):
        return False


def idea_verdict(tool, data):
    """Short outcome of an idea check: what the calculation says about the idea."""
    if tool in ("wormhole_qei", "wormhole_bit") and data.get("below_planck_length"):
        return "outside known physics"
    if tool == "wormhole_qei":
        return "passes" if data.get("allowed") else "ruled out"
    if tool in ("casimir_throat", "warp_wall_qei"):
        return "passes" if data.get("feasible") else "ruled out"
    if tool == "ctc_qubit":
        return "consistent" if data.get("classical_consistent") else "quantum-only"
    if tool == "pctc_bit":
        return "simulated only"
    if tool == "no_signal_qubit":
        return "passes" if data.get("allowed") else "ruled out"
    if tool == "wormhole_bit":
        return "passes" if data.get("feasible") else "ruled out"
    if tool in ("kerr_ctc", "time_machine_horizon"):
        return "outside known physics" if data.get("outside_known_physics") else (
            "passes" if data.get("feasible") else "ruled out")
    if tool == "gott_strings":
        return "passes" if data.get("feasible") else "ruled out"
    if tool in ("nonlinear_qm", "born_rule"):
        return "bounded" if data.get("allowed") else "ruled out"
    if tool in ("time_jump_energy", "relativistic_rocket", "light_sail", "black_hole_time"):
        return "within reach" if data.get("feasible") else "beyond today"
    return None


def read_health():
    health = {"ac_power": on_ac_power(), "cpu_util": None, "cpu_limit": None}
    cpu_before = cpu_counters()
    if cpu_before is None:
        return health
    limit = CpuLimitCounter()
    try:
        time.sleep(0.35)
        cpu_after = cpu_counters()
        health["cpu_limit"] = limit.read()
    finally:
        limit.close()
    if cpu_after and cpu_after[1] > cpu_before[1]:
        busy = 1 - (cpu_after[0] - cpu_before[0]) / (cpu_after[1] - cpu_before[1])
        health["cpu_util"] = round(max(0, min(1, busy)) * 100)
    return health


def read_gpu_temperature():
    if sys.platform != "win32":
        return None
    nvidia_smi = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
    try:
        result = subprocess.run(
            [str(nvidia_smi), "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True,
            timeout=2, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        temperatures = [int(line) for line in result.stdout.splitlines() if line.strip()]
        if temperatures and all(0 <= value <= 120 for value in temperatures):
            return max(temperatures)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def guard_reason(health, *, require_ac=True):
    if require_ac and health.get("ac_power") is not True:
        return "Automatic research waits for AC power."
    if health.get("heat_hold"):
        return health["heat_hold"]
    cpu_util = health.get("cpu_util")
    if cpu_util is None:
        return "CPU load is unavailable."
    if cpu_util >= CPU_LIMIT:
        return f"Research waits for CPU load below {CPU_LIMIT}%."
    return None


def text_or(value, fallback):
    return value if isinstance(value, str) and value.strip() else fallback


def describe_check(answer):
    result = answer.get("data", {})
    detail = answer["detail"]
    if "delta_ps" in result:
        detail += f" At {result['height_m']:g} m over {result['duration_s']:g} s, the calculated offset is {result['delta_ps']:+.3f} ps."
    if "lag_s" in result:
        detail += f" At {result['speed_fraction']:g}c, the moving clock lags by {result['lag_s']:g} s."
    if "relation" in result:
        detail += f" The tested events are {result['relation']}."
    if "difference_years" in result:
        detail += (f" On return, the home clock has advanced {result['earth_years']:.5g} years and the traveling clock "
                   f"{result['traveler_years']:.5g} years, a difference of {result['difference_years']:.5g} years.")
    if "net_us_per_day" in result:
        detail += (f" Over {result['duration_days']:g} days, gravity contributes {result['gravitational_us']:+.3f} µs "
                   f"and speed contributes {result['kinematic_us']:+.3f} µs. The net rate is {result['net_us_per_day']:+.3f} µs/day.")
    if result.get("symbolic"):
        detail += " The notebook records the SymPy check."
    return detail


@lru_cache(maxsize=1)
def calculator_digest():
    """Fingerprint of the calculator code. Editing experiments.py invalidates cached results."""
    return hashlib.sha256((ROOT / "experiments.py").read_bytes()).hexdigest()[:16]


@lru_cache(maxsize=8)
def evidence_digest(path, size, modified, inode):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_verification(directory):
    """Accept an operator's review of two independently supplied evidence files."""
    try:
        manifest_path = directory / "verified-result.json"
        if manifest_path.stat().st_size > 8192:
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if manifest["objective"] != "past_signal" or manifest["accepted"] is not True:
            return None
        reviewer = manifest["reviewer"].strip()
        finding = manifest["finding"].strip()
        if not reviewer or not finding or len(finding) > 500:
            return None
        records = manifest["evidence"]
        if len(records) != 2:
            return None
        reports = set()
        teams = set()
        hashes = set()
        for record in records:
            team = record["team"].strip().casefold()
            name = record["file"]
            evidence = (directory / name).resolve()
            if not team or not name.startswith("evidence-") or evidence.parent != directory.resolve():
                return None
            stats = evidence.stat()
            if not 0 < stats.st_size <= 16_000_000:
                return None
            digest = evidence_digest(evidence, stats.st_size, stats.st_mtime_ns, stats.st_ino)
            if digest != record["sha256"]:
                return None
            reports.add(name.casefold())
            teams.add(team)
            hashes.add(digest)
        if min(len(reports), len(teams), len(hashes)) != 2:
            return None
        return {"status": "Reviewer accepted", "finding": finding, "outcome": f"Two evidence files recorded. Reviewer: {reviewer[:120]}."}
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return None


class Lab:
    def __init__(self, directory, notebook=None):
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.notebook = notebook or self.directory / "research-memory.md"
        self.figures = self.directory / "figures"
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.directory / "lab.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, cycle INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS papers (id TEXT PRIMARY KEY, json TEXT NOT NULL, fetched_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS tests (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL, detail TEXT NOT NULL);
        """)
        if "data" not in {row[1] for row in self.db.execute("PRAGMA table_info(tests)")}:
            self.db.execute("ALTER TABLE tests ADD COLUMN data TEXT NOT NULL DEFAULT '{}' ")
        self.learning = learning.Learning(self.db, self.lock)
        self.research = research.Research(self.db, self.lock)
        self.teacher = teacher.Teacher(self.db, self.lock, self.directory, self.research)
        self.training = None      # Summary of the saved Qwen training examples; rebuilt with the journal export.
        self.novelty_after = 0.0  # Back-off for the prior-work search after an error.
        self.scout = scout.Scout(self.db, self.lock, self.teacher, self.research)
        self.bench = reliability_bench.Bench(self.db, self.lock)   # Weekly hidden-answer test of the writer.
        self.judge = judge.Judge(self.db, self.lock, self.directory)
        def read(name, default):
            with self.lock:
                return self._read(name, default)

        def write(**settings):
            with self.lock:
                self._write(**settings)

        self.openrouter = openrouter.OpenRouter(self.directory, read, write)   # The local Qwen is the fallback.
        self.reports = report.Reports(self.db, self.lock, self.directory)
        self.dossiers = dossier.Dossiers(self.db, self.lock, self.directory)
        self.dossier_after = 0.0  # Chapters are written one at a time, CHAPTER_GAP apart.
        self.journal_path = self.notebook.with_name("lab-journal.md")
        self.meaning = None       # (vector index, embedder, reranker) once search by meaning is on; see enable_meaning_search.
        self.corpus = None        # Full-text passages of the key papers (corpus.py), opened with search by meaning.
        self.key_papers = ([], 0.0)   # (key papers, when chosen); rechosen once a day.
        self._load_openalex_key()
        self._restore_archived_sources()
        self.paused = bool(self._read("paused", False))
        self.next_run = float(self._read("next_run", 0))
        if not self._read("continuous_scans", False):
            self.next_run = min(self.next_run, time.time())
            self._write(continuous_scans=True, next_run=self.next_run)
        self.cycles = int(self._read("cycles", 0))
        self.active = False
        self.run_requested = False
        self.plotting = False
        self.checking = False
        self.reviewing = False
        self.review_after = float(self._read("review_after", 0))
        self.review_retry_at = 0
        self.cpu_hot_samples = 0
        self.last_gpu_job = None
        self.report_retry_at = 0.0
        self.journal_cloud_retry_at = 0.0
        self.keep_awake = False
        # Per-job failure tracking, so one broken GPU job cannot starve the others.
        self.gpu_failures = {"journal": 0, "ledger": 0}
        self.gpu_failure_times = []   # When GPU jobs really failed; the health box counts the last hour.
        self.gpu_skip_until = {"journal": 0.0, "ledger": 0.0}
        self.cpu_cool_until = float(self._read("cpu_cool_until", 0))
        self.thermal_until = float(self._read("thermal_until", 0))
        self.thermal_trip = self._read("thermal_trip", None)
        if self.thermal_until and self.thermal_trip is None:
            self.thermal_trip = self._legacy_trip_temperature()
        self.gpu_temperature = None
        self.review_finished = threading.Event()
        self.review_finished.set()
        self.phase = "Waiting for the next research cycle"
        self.health = {}
        self.resource_hold = None
        self.ranked = self._read("ranked", [])
        self.stop = threading.Event()
        self.cancel_cycle = threading.Event()
        self.wake = threading.Event()
        self.worker = None

    def _load_openalex_key(self):
        """Keys in openalex-key.txt and semantic-scholar-key.txt work for the Windows task, which does not see
        shell variables. Both are optional."""
        for name, variable in (("openalex-key.txt", "OPENALEX_API_KEY"), ("semantic-scholar-key.txt", "SEMANTIC_SCHOLAR_API_KEY")):
            path = self.directory / name
            if os.environ.get(variable) or not path.is_file():
                continue
            try:
                key = path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):
                continue
            if re.fullmatch(r"[A-Za-z0-9_-]{8,128}", key):
                os.environ[variable] = key

    ABSTRACT_BATCH = 50

    def _fill_abstracts(self, all_papers, fetch):
        """Ask OpenAlex once per cycle for abstracts of up to 50 saved papers that lack one. Each paper is asked
        about only once (abstract_checked), so the request never repeats. all_papers is updated in place."""
        waiting = [paper for paper in all_papers
                   if not paper.get("abstract") and not paper.get("abstract_checked") and "/" in str(paper.get("id"))]
        batch = waiting[:self.ABSTRACT_BATCH]
        if not batch:
            return 0
        try:
            found = fetch([paper["id"] for paper in batch])
        except Exception:   # A failed request leaves the papers to be tried on a later cycle.
            return 0
        if found is None:   # OpenAlex could not be asked (paused or unreachable): try these again later.
            return 0
        checked = timestamp()
        with self.lock, self.db:
            for paper in batch:
                paper["abstract_checked"] = checked
                if found.get(paper["id"]):
                    paper.update(abstract=found[paper["id"]], evidence_kind="abstract")
                self.db.execute("UPDATE papers SET json=? WHERE id=?", (json.dumps(paper), paper["id"]))
        return sum(1 for paper in batch if found.get(paper["id"]))

    def _read(self, key, default):
        row = self.db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def _write(self, **settings):
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO settings VALUES (?, ?)",
                                [(key, json.dumps(value)) for key, value in settings.items()])

    def _pending_reviews(self):
        pending = self._read("pending_review", None)
        return [pending] if type(pending) is int else (pending or [])

    def _restore_archived_sources(self):
        if self._read("source_archive_restored", False):
            return
        with self.db:
            for row in self.db.execute("SELECT at,data FROM tests"):
                for paper in json.loads(row["data"]).get("sources", []):
                    if paper.get("id"):
                        self.db.execute("INSERT OR IGNORE INTO papers VALUES (?,?,?)",
                                        (paper["id"], json.dumps(paper), datetime.fromisoformat(row["at"]).timestamp()))
            self.db.execute("INSERT INTO settings VALUES ('source_archive_restored','true')")

    def source_archive(self, query, offset, limit=25):
        terms = ("title", "source", "provider", "year", "abstract", "doi")
        searchable = " || ' ' || ".join(f"coalesce(json_extract(json,'$.{field}'),'')" for field in terms)
        where, args = (f" WHERE instr(lower({searchable}), lower(?)) > 0", (query,)) if query else ("", ())
        with self.lock:
            total = self.db.execute("SELECT count(*) FROM papers" + where, args).fetchone()[0]
            rows = self.db.execute("SELECT json FROM papers" + where + " ORDER BY rowid DESC LIMIT ? OFFSET ?",
                                   (*args, limit, offset)).fetchall()
        return {"papers": [json.loads(row[0]) for row in rows], "total": total, "offset": offset, "limit": limit}

    def earlier_checks(self, before):
        with self.lock:
            rows = self.db.execute(
                "SELECT id,at,name,status,detail,data FROM tests WHERE id < ? ORDER BY id DESC LIMIT 31", (before,),
            ).fetchall()
            return {"tests": [self._test_view(row) for row in rows[:30]], "more": len(rows) > 30}

    def event(self, kind, text):
        with self.lock, self.db:
            self.db.execute("INSERT INTO events(at,kind,text,cycle) VALUES (?,?,?,?)", (timestamp(), kind, text, self.cycles + int(self.active)))
            self.db.execute("DELETE FROM events WHERE id <= (SELECT max(id)-1800 FROM events)")

    def memory_rows(self, limit):
        with self.lock:
            records = self.db.execute("SELECT * FROM tests ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{**json.loads(record["data"]), "at": record["at"], "name": record["name"],
                 "status": record["status"], "detail": record["detail"]} for record in records]

    def recall(self, query):
        rows = self.memory_rows(60)
        words = set(query.casefold().split())

        def relevance(record):
            prior = record.get("query", "").casefold()
            return prior == query.casefold(), len(words.intersection(prior.split()))

        relevant = sorted((row for row in rows if relevance(row)[1]), key=relevance, reverse=True)[:2]
        return "\n".join(
            f"{row.get('query', '')}: {row['name']} {row['status']}. {row['detail'][-200:]} "
            + (f"Tentative note: {row['note'].splitlines()[0][:140]}" if row.get("note") else "")
            for row in relevant
        )

    def record_cycle(self, answer, detail, provenance, *, manual=False, retry_delay=0):
        with self.lock:
            cycle = self.cycles + 1
            next_run = time.time() + retry_delay
            at = timestamp()
            metadata = {**provenance, **({"manual": True} if manual else {"cycle": cycle})}
            with self.db:
                check = self.db.execute("INSERT INTO tests(at,name,status,detail,data) VALUES (?,?,?,?,?)",
                                        (at, answer["name"], answer["status"], detail, json.dumps(metadata)))
                self.db.execute("INSERT INTO events(at,kind,text,cycle) VALUES (?,?,?,?)", (at, "test", detail, 0 if manual else cycle))
                if not manual:
                    pending = self._pending_reviews()
                    queued = self.db.execute(
                        "SELECT 1 FROM tests WHERE name=? AND id IN (SELECT value FROM json_each(?)) LIMIT 1",
                        (answer["name"], json.dumps(pending)),
                    ).fetchone()
                    # A reused result was already reviewable when first computed.
                    if (answer["status"] == "pass" and not queued and "cached_from" not in provenance
                            and not self._already_reviewed(check.lastrowid)):
                        pending.append(check.lastrowid)
                    self.db.executemany("INSERT OR REPLACE INTO settings VALUES (?, ?)",
                                        [("cycles", json.dumps(cycle)), ("next_run", json.dumps(next_run)),
                                         ("pending_review", json.dumps(pending))])
            if not manual:
                self.cycles, self.next_run = cycle, next_run
            return check.lastrowid

    def manual_check(self, tool, args, *, followup_review=None, origin=None):
        from experiments import run_experiment, validate_experiment

        try:
            values = validate_experiment(tool, args)
        except ValueError as error:
            return 400, {"ok": False, "message": str(error)}
        with self.lock:
            if self.thermal_until:
                return 409, {"ok": False, "message": THERMAL_HOLD}
            if self.active or self.checking or self.plotting or self.reviewing or self.stop.is_set():
                return 409, {"ok": False, "message": "Wait for the current lab operation to finish."}
            self.checking = True
        try:
            if hold := guard_reason(self._sample(), require_ac=False):
                return 409, {"ok": False, "message": hold}
            result = run_experiment(tool, values)
            detail = describe_check(result)
            provenance = {"inputs": values, "result": result.get("data", {})}
            if followup_review is not None or origin:
                verification = verify_case(tool, values, result)
                if not verification["passed"]:
                    result["status"] = "fail"
                detail += " " + verification["summary"]
                provenance["verification"] = verification
                if followup_review is not None:
                    provenance["followup_review"] = followup_review
                provenance.update(origin or {})
            check_id = self.record_cycle(result, detail, provenance, manual=True)
            if followup_review is not None:
                self.learning.mark_followup(followup_review, result["status"] == "pass")
            with self.lock:
                row = self.db.execute("SELECT id,at,name,status,detail,data FROM tests WHERE id=?", (check_id,)).fetchone()
                check = self._test_view(row)
            self._export_or_report()
            passed = result["status"] == "pass"
            return 200, {"ok": passed, "message": "Calculation saved." if passed else detail, "check": check}
        finally:
            with self.lock:
                self.checking = False
            self.wake.set()

    def run_followup(self, review_id):
        candidate = self.learning.followup_for(review_id) if learning.positive_id(review_id) else None
        if not candidate:
            return 404, {"ok": False, "message": "This review has no saved sandbox follow-up."}
        return self.manual_check(candidate["tool"], candidate["args"], followup_review=review_id)

    def review_check(self, check_id, focus, *, automatic=False):
        if not learning.positive_id(check_id) or not isinstance(focus, str) or len(focus) > 160:
            return 400, {"ok": False, "message": "Choose a saved check and keep the focus under 160 characters."}
        with self.lock:
            if automatic and self.paused:
                return 409, {"ok": False, "message": "Automatic research is paused."}
            check = self.db.execute("SELECT id,name,status,detail,data FROM tests WHERE id=?", (check_id,)).fetchone()
            if not check:
                return 404, {"ok": False, "message": "This saved check is no longer available."}
            if check["status"] != "pass":
                return 422, {"ok": False, "message": "Choose a calculation that passed its checks."}
            use_cloud = automatic and self.openrouter.available()
            if not use_cloud and (busy := self._claim_gpu()):
                return busy

        def prepare():
            nonlocal focus
            focus = " ".join(focus.split())
            lessons = self.learning.active_for(check["name"])
            arm = learning.choose_arm(lessons)
            if arm == "without_lessons":
                lessons = []
            provenance = json.loads(check["data"])
            choices = followup_cases(check["name"], provenance.get("inputs"))
            sources = learning.comparison_sources(provenance)

            def finish(raw):
                try:
                    draft = learning.parse_review(raw)
                except ValueError as error:
                    return 422, {"ok": False, "message": str(error)}
                learning.resolve_followup(draft, check["name"], choices)
                score = learning.score_review(draft, check, self.learning.earlier_lessons(check["name"]), choices, sources)
                saved = self.learning.save_review(timestamp(), check, focus, draft, lessons, sources, score=score, arm=arm)
                learned = self._auto_learn(saved, score)
                self._export_or_report()
                return 200, {"ok": True, "message": "Review saved and its lesson learned automatically." if learned
                             else "Review saved as a draft.", "review": saved}

            prompt = learning.review_prompt(check, focus, lessons, choices, sources)
            return prompt, lambda text, should_stop: learning.run_model(text, should_stop=should_stop), finish

        if use_cloud:
            prompt, _, finish = prepare()
            schema = {"type": "object", "required": list(learning.REVIEW_FIELDS), "additionalProperties": False,
                      "properties": {key: {"type": "string", "maxLength": limit}
                                     for key, limit in learning.REVIEW_FIELDS.items()}}
            try:
                code, result = finish(self.openrouter.call(prompt, schema, max_tokens=900))
                if code == 200:
                    return code, {**result, "writer": self.openrouter.model}
            except openrouter.OpenRouterError as error:
                self.event("guard", f"OpenRouter review failed: {str(error)[:200]} Using the local Qwen.")
            # Fall back to Qwen on the GPU.
            with self.lock:
                if busy := self._claim_gpu():
                    return busy
        return self._gpu_job(automatic, prepare)

    def _claim_gpu(self):
        """Call with the lock held. Marks the GPU busy, or returns the reason it cannot start."""
        if self.active or self.checking or self.plotting or self.reviewing or self.stop.is_set():
            return 409, {"ok": False, "message": "Wait for the current lab operation to finish."}
        if time.time() < self.review_after:
            return 409, {"ok": False, "message": "The next review opens after a two-minute break."}
        self.reviewing = True
        self.review_finished.clear()
        return None

    def _gpu_job(self, automatic, prepare):
        """Run one bounded Qwen job under the AC, CPU, CPU-heat and GPU-temperature guards.

        The caller has claimed the GPU. prepare() returns (prompt, run, finish), where
        run(prompt, should_stop) returns raw model text and finish(raw) returns (code, result).
        """
        started = False
        stopped_by = None
        cpu_sample_after = 0
        gpu_sample_after = 0

        def should_stop(*, final_gpu_check=False):
            nonlocal cpu_sample_after, gpu_sample_after, stopped_by
            if self.stop.is_set() or stopped_by or (automatic and self.paused):
                return True

            now = time.monotonic()
            if now >= cpu_sample_after:
                health = self._sample()
                cpu_sample_after = now + REVIEW_CPU_SAMPLE_SECONDS
                if health.get("ac_power") is not True:
                    stopped_by = "The review stopped when AC power disconnected."
                elif health.get("cpu_util") is None or health["cpu_util"] >= REVIEW_ACTIVE_CPU_LIMIT:
                    stopped_by = "The review stopped because CPU load was high or unavailable."
                elif health.get("heat_hold"):
                    stopped_by = "The review stopped because the CPU is being slowed for heat."

            if not stopped_by and (final_gpu_check or now >= gpu_sample_after):
                temperature = self._sample_gpu()
                gpu_sample_after = now + REVIEW_GPU_SAMPLE_SECONDS
                if temperature is None:
                    stopped_by = "The review stopped because GPU temperature became unavailable."
                elif temperature >= REVIEW_GPU_STOP_LIMIT:
                    stopped_by = f"The review stopped because the GPU reached {temperature} °C."
            return stopped_by is not None

        try:
            model = learning.model_status()
            if not model["available"]:
                return 503, {"ok": False, "message": model["detail"]}
            health = self._sample()
            if health.get("ac_power") is not True:
                return 409, {"ok": False, "message": "Plug in AC power to run a Qwen review."}
            if hold := guard_reason(health, require_ac=False):
                return 409, {"ok": False, "message": hold}
            if hold := self._thermal_gate():
                return 409, {"ok": False, "message": hold}
            prompt, run, finish = prepare()
            with self.lock:
                self.review_after = time.time() + REVIEW_BUDGET + REVIEW_COOLDOWN
                self._write(review_after=self.review_after)
            started = True
            now = time.monotonic()
            cpu_sample_after = now + REVIEW_CPU_SAMPLE_SECONDS
            gpu_sample_after = now + REVIEW_GPU_SAMPLE_SECONDS
            try:
                raw = run(prompt, should_stop)
            except (OSError, RuntimeError, ValueError) as error:
                if stopped_by or (automatic and self.paused):
                    return 409, {"ok": False, "message": stopped_by or "Automatic research is paused."}
                message = str(error) if isinstance(error, (RuntimeError, ValueError)) else "The GPU review could not start."
                return 503, {"ok": False, "message": message}
            if should_stop(final_gpu_check=True):
                return 409, {"ok": False, "message": stopped_by or "The review stopped."}
            return finish(raw)
        finally:
            with self.lock:
                self.reviewing = False
                if started:
                    self.review_after = time.time() + REVIEW_COOLDOWN
                    self._write(review_after=self.review_after)
            self.review_finished.set()
            self.wake.set()

    def auto_learning(self):
        """Automatic learning is on unless you turned it off or the lesson experiment shows lessons hurt."""
        if not self._read("auto_learning", True):
            return {"on": False, "reason": "Turned off by you. Lessons wait for your approval."}
        if self.learning.experiment_summary()["lessons_hurt"]:
            return {"on": False, "reason": "Paused automatically: reviews with lessons scored lower than reviews without."}
        return {"on": True, "reason": "Good lessons are approved automatically, up to "
                                      f"{learning.MAX_ACTIVE_LESSONS_PER_TOOL} per calculation."}

    def _auto_learn(self, review, score):
        if not self.auto_learning()["on"] or not learning.worth_keeping(score):
            return False
        code, _ = self.learning.approve(timestamp(), review["id"], review["lesson"][:360])
        if code != 200:
            return False
        retired = self.learning.enforce_cap(review["tool"])
        self.event("review", f"Learned a lesson automatically from review #{review['id']}"
                   + (f" and retired {retired} older one." if retired else "."))
        return True

    def update_lesson(self, request):
        action = request.get("action")
        if action == "auto":
            enabled = request.get("enabled")
            if type(enabled) is not bool:
                return 400, {"ok": False, "message": "Say whether automatic learning should be on."}
            self._write(auto_learning=enabled)
            return 200, {"ok": True, "message": "Automatic learning is on." if enabled
                         else "Automatic learning is off. Lessons wait for your approval."}
        if action == "forget":
            memory_id = request.get("id")
            if not learning.positive_id(memory_id) or not self.research.forget_memory(memory_id):
                return 404, {"ok": False, "message": "This memory is no longer available."}
            return 200, {"ok": True, "message": "Memory forgotten. The lab will not use it again."}
        if action == "approve":
            code, result = self.learning.approve(timestamp(), request.get("review_id"), request.get("text"))
        elif action == "archive":
            code, result = self.learning.archive(request.get("id"))
        else:
            return 400, {"ok": False, "message": "Choose a lesson action."}
        if code == 200:
            self._export_or_report()
        return code, result

    def _plot_path(self, check_id):
        return self.figures / f"check-{check_id}.png"

    def generate_plot(self, check_id):
        from plots import plot_spec, render_plot

        if type(check_id) is not int or not 0 < check_id <= 2**63 - 1:
            return 400, {"ok": False, "message": "Choose a saved check to draw a figure."}
        path = self._plot_path(check_id)
        result = {"ok": True, "url": f"/api/plots/{check_id}.png", "message": "Figure ready."}
        with self.lock:
            check = self.db.execute("SELECT name,status,data FROM tests WHERE id=?", (check_id,)).fetchone()
            if not check:
                return 404, {"ok": False, "message": "This check is no longer in the notebook."}
            data = json.loads(check["data"]).get("result", {})
            if check["status"] != "pass" or not plot_spec(check["name"], data):
                return 422, {"ok": False, "message": "This check has no figure to draw."}
            if path.is_file():
                return 200, result
            if self.thermal_until:
                return 409, {"ok": False, "message": THERMAL_HOLD}
            if self.plotting or self.active or self.checking or self.reviewing:
                return 409, {"ok": False, "message": "Try again when the current check or figure finishes."}
            self.plotting = True
        try:
            if hold := guard_reason(self._sample(), require_ac=False):
                return 409, {"ok": False, "message": hold}
            png = render_plot(check["name"], data, self.figures)
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(png)
            temporary.replace(path)
            return 200, result
        except (OSError, ValueError, RuntimeError) as error:
            message = str(error) if isinstance(error, (ValueError, RuntimeError)) else "The figure could not be saved locally."
            return 503, {"ok": False, "message": message}
        finally:
            with self.lock:
                self.plotting = False
            self.wake.set()

    def plot_bytes(self, check_id):
        path = self._plot_path(check_id)
        try:
            with path.open("rb") as file:
                png = file.read(512_001)
        except OSError:
            return None
        return png if len(png) <= 512_000 else None

    def _test_view(self, row):
        from plots import plot_spec

        record = dict(row)
        provenance = json.loads(record["data"])
        record["data"] = provenance.get("result", {})
        if "verification" in provenance:
            record["verification"] = provenance["verification"]
        if "followup_review" in provenance:
            record["followup_review"] = provenance["followup_review"]
        if "cached_from" in provenance:
            record["cached_from"] = provenance["cached_from"]
        if provenance.get("manual"):
            record["manual"] = True
        if record["status"] == "pass" and (spec := plot_spec(record["name"], record["data"])):
            check_id = record["id"]
            record["plot"] = {**spec, "url": f"/api/plots/{check_id}.png" if self._plot_path(check_id).is_file() else None}
        return record

    def export_memory(self):
        rows = self.memory_rows(40)
        lines = ["# TimeLine research memory", "", FOCUS["summary"], "",
                 "SQLite stores completed cycles and manual checks. This notebook shows the 40 most recent checks. Historical model notes are hypotheses. Calculation results describe simulated scenarios.", ""]
        if not rows:
            lines.extend(["No completed cycles yet.", ""])
        for row in rows:
            title = f"Cycle {row['cycle']}" if row.get("cycle") else "Manual calculation" if row.get("manual") else "Earlier result"
            lines.extend([f"## {title}", "", notebook_text(row["at"]), ""])
            if row.get("query"):
                lines.extend(["**Research query.** " + notebook_text(row["query"]), ""])
            if row.get("retrieval"):
                counts = ", ".join(f"{name} {count}" for name, count in row["retrieval"].items())
                lines.extend(["**Records returned.** " + notebook_text(counts), ""])
            if row.get("note"):
                label = "Tentative lab note" if row.get("model") else "Research note"
                lines.extend([f"**{label}.** " + notebook_text(row["note"]), ""])
            if row.get("prior_research"):
                lines.extend(["**Related checks.** " + notebook_text(row["prior_research"][:450]), ""])
            lines.extend([f"**Calculation {notebook_text(row['status'])}.** " + notebook_text(row["detail"]), ""])
            if row.get("prediction"):
                lines.extend(["**Prediction.** " + notebook_text(row["prediction"]), "",
                              "**Reference check.** " + notebook_text(row["verification"]["summary"]), "",
                              "**Inputs.** " + notebook_text(json.dumps(row["inputs"])), ""])
            if row.get("result", {}).get("symbolic"):
                symbolic = row["result"]["symbolic"]
                lines.extend(["**Symbolic check.** " + notebook_text(json.dumps(symbolic, ensure_ascii=False)[:650]), ""])
            if row.get("sources"):
                lines.extend(["**Papers ranked for this check**", ""])
                for source in row["sources"]:
                    lines.append("- " + notebook_source(source))
                lines.append("")
        reviews = self.learning.recent_reviews(8)
        lessons = self.learning.recent_lessons(20)
        if reviews:
            lines.extend(["## Qwen review drafts", ""])
            for review in reviews:
                lines.extend([f"### Check {review['check_id']}", "", notebook_text(review["note"]), "",
                              "**Suggested next check.** " + notebook_text(review["next_check"]), ""])
                for source in review["source_pair"]:
                    lines.extend([f"- Paper {source['label']} ({source['year']}) · {notebook_source(source)}"])
                if review["source_pair"]:
                    lines.append("")
        experiment = self.learning.experiment_summary()
        if any(arm["reviews"] for arm in experiment["arms"].values()):
            lines.extend(["## Lesson experiment", "",
                          "Each review randomly includes or omits the saved lessons. Scores are rule-based: grounded in "
                          "the check, a new lesson, a runnable follow-up, and a follow-up that passed.", ""])
            for name, arm in experiment["arms"].items():
                mean = "no score yet" if arm["mean_score"] is None else f"mean score {arm['mean_score']:.0%}"
                lines.append(f"- {name.replace('_', ' ').capitalize()}: {arm['reviews']} reviews, {mean}")
            lines.extend(["", notebook_text(experiment["detail"]), ""])
        if lessons:
            lines.extend(["## Reviewed lessons", ""])
            for lesson in lessons:
                state = "Active" if lesson["active"] else "Archived"
                lines.append(f"- {state} · {notebook_text(lesson['tool'])} · {notebook_text(lesson['text'])} (used {lesson['uses']} times)")
        temporary = self.notebook.with_suffix(".tmp")
        temporary.write_text("\n".join(lines), encoding="utf-8")
        temporary.replace(self.notebook)

    def snapshot(self):
        from experiments import tool_catalog
        from papers import openalex_status

        verified = read_verification(self.directory)
        model = learning.model_status()
        with self.lock:
            pending_reviews = self._pending_reviews()
            if verified:
                mode, phase = "complete", "Independent evidence recorded"
            elif self.paused:
                mode, phase = "paused", "Paused by the operator"
            elif self.thermal_until:
                mode = "cooldown"
                phase = THERMAL_HOLD if self.thermal_until > time.time() else (
                    f"Cooldown elapsed. Waiting for a GPU reading below {REVIEW_GPU_RESUME_LIMIT} °C."
                )
            elif self.resource_hold:
                mode, phase = "cooldown", self.resource_hold
            elif self.active:
                mode, phase = "researching", self.phase
            elif self.reviewing and pending_reviews:
                mode, phase = "researching", "Skeptic and review · Qwen is working on the GPU: a review, a paper for the map, or a journal entry"
            elif pending_reviews:
                mode, phase = "waiting", f"Skeptic and review · Check #{pending_reviews[0]} is queued"
            else:
                mode, phase = "waiting", self.phase
            event_rows = self.db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 45").fetchall()
            test_rows = self.db.execute("SELECT id,at,name,status,detail,data FROM tests ORDER BY id DESC LIMIT 30").fetchall()
            paper_count = self.db.execute("SELECT count(*) FROM papers").fetchone()[0]
            test_count = self.db.execute("SELECT count(*) FROM tests").fetchone()[0]
            return {
                "mode": mode, "running": self.active, "phase": phase,
                "scan_requested": self.run_requested,
                "next_run": None if self.paused or verified or self.active else timestamp(max(time.time(), self.next_run)),
                "model": None, "focus": FOCUS,
                "execution": {"mode": "cpu", "model_enabled": False, "cpu_limit": CPU_LIMIT},
                "thermal": {"temperature": self.gpu_temperature, "resume_limit": REVIEW_GPU_RESUME_LIMIT,
                            "stop_limit": REVIEW_GPU_STOP_LIMIT,
                            "hold_until": timestamp(self.thermal_until) if self.thermal_until else None},
                "health": {**self.health, "keep_awake": self.keep_awake}, "tools": tool_catalog(),
                "openalex": openalex_status(), "lab_health": self.health_report(),
                "teacher": self.teacher.summary(), "scout": self.scout.summary(), "judge": self.judge.summary(),
                "training": self.training,
                "case": self.case_summary(),
                "reliability": self.bench.summary(),
                "reports": {"items": self.reports.list(), "pending": self.reports.pending(), "status": self.reports.status},
            "dossiers": {"items": self.dossiers.list(), "pending": self.dossiers.pending(), "status": self.dossiers.status},
            "openrouter": self.openrouter.summary(),
                "knowledge": {
                    "journal": self.db.execute("SELECT count(*) FROM journal").fetchone()[0],
                    "scout": self.db.execute("SELECT count(*) FROM scout_ideas").fetchone()[0],
                    "lessons": self.db.execute("SELECT count(*) FROM lessons WHERE active=1").fetchone()[0],
                    "memory": self.db.execute("SELECT count(*) FROM memory WHERE active=1").fetchone()[0],
                    "tools": len(tool_catalog()),
                },
                "ladder": {"steps": [{"number": n, "name": name, "meaning": meaning} for n, name, meaning in ladder.STEPS],
                           "ideas": self.ladders(30)},
                "research": {"ledger": self.research.proposal_map(), "journal": self.research.entries(5),
                             "queries": self.research.queries()[:20],
                             "cpu_heat": {"limit": CPU_HEAT_LIMIT, "resume": CPU_HEAT_RESUME,
                                          "cooling_until": timestamp(self.cpu_cool_until) if self.cpu_cool_until else None}},
                "learning": {"model": model, "reviews": self.learning.recent_reviews(),
                             "auto": self.auto_learning(), "memory": self.research.memories(),
                             "experiment": self.learning.experiment_summary(),
                             "lessons": self.learning.recent_lessons(), "busy": self.reviewing,
                             "retry_after": timestamp(self.review_after) if self.review_after > time.time() else None},
                "stats": {"cycles": self.cycles, "papers": paper_count, "checks": test_count},
                "events": [dict(row) for row in event_rows], "papers": self.ranked,
                "source_archive": True,
                "tests": [self._test_view(row) for row in test_rows],
                "report": verified or {"status": "Open", "finding": "No independently verified evidence of a signal to the past has been recorded.",
                                       "outcome": "Clock and causality software tests check calculations. The objective stays open for experimental evidence."},
            }

    def action(self, name):
        with self.lock:
            if name == "pause":
                if not self.paused:
                    self.paused = True
                    self.run_requested = False
                    self.cancel_cycle.set()
                    self._write(paused=True)
                    self.event("system", "Automatic research paused.")
                message = "Research paused."
            elif name == "resume":
                if self.paused:
                    self.paused = False
                    self.next_run = time.time()
                    self._write(paused=False, next_run=self.next_run)
                    self.event("system", "Research resumed. The resource guard still applies.")
                message = "Research resumed."
            elif name == "run":
                if self.paused:
                    return False, "Resume research before requesting a scan."
                if self.thermal_until:
                    return False, THERMAL_HOLD
                if self.resource_hold:
                    return False, self.resource_hold
                if read_verification(self.directory):
                    return False, "This objective is closed with recorded evidence."
                if not self.run_requested:
                    self.event("system", "Cycle requested from the dashboard.")
                self.run_requested = True
                message = "Search queued. It will start when the worker and resource guard allow it."
            else:
                return False, "Unknown action."
        self.wake.set()
        return True, message

    def enable_meaning_search(self):
        """Start the local embedding model and reranker in the background and, once they answer, search by
        meaning as well as by keywords. Off by default (tests never start a model server); main() turns it on."""
        import embeddings

        def begin():
            index = embeddings.VectorIndex(self.directory / "vectors.sqlite3")
            embedder = embeddings.Embedder()
            if not embedder.start():
                index.close()
                self.event("system", "Search by meaning is off: the local embedding model is not installed or did "
                                     "not start. Keyword search continues.")
                return
            reranker = embeddings.Reranker()
            if not reranker.start(wait=120):
                reranker = None   # Search by meaning still works; the best candidates are just not reordered.
            import corpus

            self.corpus = corpus.Corpus(self.directory / "passages.sqlite3")
            self.meaning = (index, embedder, reranker)
            self.scout.rank = lambda query, library, limit: self._ranked(query, library, limit)
            self.event("system", f"Search by meaning is on ({index.count():,} papers indexed so far)"
                       + (", with a reranker reading the best 50 candidates." if reranker else
                          "; the reranker is not installed or did not start."))

        threading.Thread(target=begin, name="embeddings", daemon=True).start()

    def _search_library(self, query, all_papers):
        """Rank saved papers for a query: by meaning and keywords when available, else keywords alone.
        New or changed papers are embedded first, up to 300 per cycle."""
        from papers import rank_papers

        if not self.meaning:
            return rank_papers(query, all_papers, limit=8)
        import embeddings

        index, embedder, _ = self.meaning
        try:
            index.add(all_papers, embedder, limit=300, should_stop=self.stop.is_set)
        except OSError:
            pass   # The model server is busy or restarting; search with what is indexed.
        ranked = self._ranked(query, all_papers, 8)
        self._grow_corpus(all_papers)
        return ranked

    def _grow_corpus(self, all_papers, per_cycle=2):
        """Read the full text of up to two more key papers each cycle; the key papers are rechosen daily."""
        if not self.corpus:
            return
        chosen, when = self.key_papers
        try:
            if not chosen or time.time() - when > 24 * 60 * 60:
                chosen = self.corpus.key_papers(all_papers, self._ranked)
                self.key_papers = (chosen, time.time())
            read = self.corpus.add_papers(chosen, self.meaning[1], budget=per_cycle, should_stop=self.stop.is_set)
        except OSError:
            return
        if read:
            summary = self.corpus.summary()
            self.event("search", f"Read the full text of {read} more key paper{'s' if read != 1 else ''}; "
                                 f"{summary['papers_read']} papers ({summary['passages']:,} passages) are now available to cite.")

    def _ranked(self, query, library, limit):
        """Keywords and meaning fused, then the best 50 reordered by the reranker when it is running."""
        import embeddings

        index, embedder, reranker = self.meaning
        depth = embeddings.RERANK_DEPTH if reranker else limit
        candidates = embeddings.hybrid_rank(query, library, depth, index, embedder)
        return embeddings.rerank(query, candidates, reranker, limit)

    def start(self):
        from experiments import tool_digest

        # A dead end is only as good as the check that made it: drop those whose check code has since changed.
        if retired := self.research.retire_stale_memories(tool_digest):
            self.event("system", f"Retired {retired} dead end(s) because the check that produced them has changed.")
        self._export_or_report()
        self._export_journal()
        self.worker = threading.Thread(target=self._loop, name="research", daemon=True)
        self.worker.start()

    def _export_or_report(self):
        try:
            with self.lock:
                self.export_memory()
        except OSError:
            self.event("system", "The notebook could not be updated. Research remains stored in SQLite.")

    def close(self):
        self.stop.set()
        self.cancel_cycle.set()
        self.wake.set()
        if self.worker:
            self.worker.join(timeout=20)
            if self.worker.is_alive():
                return
        if not self.review_finished.wait(5):
            return
        if self.meaning:
            index, embedder, reranker = self.meaning
            for server in (embedder, reranker):
                if server:
                    server.stop()
            index.close()
        if self.corpus:
            self.corpus.close()
        self.db.close()

    def _sample(self):
        health = read_health()
        with self.lock:
            limit, now = health.get("cpu_limit"), time.time()
            self.cpu_hot_samples = self.cpu_hot_samples + 1 if limit is not None and limit < CPU_HEAT_LIMIT else 0
            if self.cpu_hot_samples >= CPU_HEAT_SAMPLES and not self.cpu_cool_until:
                self.cpu_cool_until = now + CPU_COOLDOWN
                self._write(cpu_cool_until=self.cpu_cool_until)
                self.event("guard", f"The CPU is being slowed for heat ({limit}% of its normal limit). "
                                    f"Research rests for {CPU_COOLDOWN // 60} minutes.")
            if self.cpu_cool_until:
                if now < self.cpu_cool_until:
                    health["heat_hold"] = f"The CPU is cooling down until {timestamp(self.cpu_cool_until)}."
                elif limit is not None and limit < CPU_HEAT_RESUME:
                    health["heat_hold"] = f"Research waits for the CPU limit to recover above {CPU_HEAT_RESUME}%."
                else:
                    self.cpu_cool_until = 0
                    self._write(cpu_cool_until=0)
                    self.event("guard", "The CPU has cooled down. Research resumes.")
            self.health = health
        return health

    def _sample_gpu(self):
        temperature = read_gpu_temperature()
        with self.lock:
            self.gpu_temperature = temperature
            if temperature is not None and temperature >= REVIEW_GPU_STOP_LIMIT and not self.thermal_until:
                self._start_thermal_hold(temperature)
        return temperature

    def _start_thermal_hold(self, temperature):
        self.thermal_until = time.time() + THERMAL_COOLDOWN
        self.thermal_trip = temperature
        self._write(thermal_until=self.thermal_until, thermal_trip=temperature)
        self.event("guard", f"GPU reached {temperature} °C. Research will rest for at least one hour.")

    def _legacy_trip_temperature(self):
        row = self.db.execute(
            "SELECT at,text FROM events WHERE kind='guard' AND text LIKE 'GPU reached %' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row:
            match = re.fullmatch(r"GPU reached (\d+) °C\. Research will rest for at least one hour\.", row["text"])
            started = datetime.fromisoformat(row["at"]).timestamp()
            if match and abs(started - (self.thermal_until - THERMAL_COOLDOWN)) <= 2:
                return int(match[1])
        return None

    def _clear_thermal_hold(self, note):
        self.thermal_until = 0
        self.thermal_trip = None
        self._write(thermal_until=0, thermal_trip=None)
        self.event("guard", note)

    def _recheck_legacy_hold(self):
        with self.lock:
            if self.thermal_trip is None or self.thermal_trip >= REVIEW_GPU_STOP_LIMIT:
                return
            temperature = self._sample_gpu()
            if temperature is None:
                return
            if temperature >= REVIEW_GPU_STOP_LIMIT:
                self._start_thermal_hold(temperature)
            elif temperature < REVIEW_GPU_RESUME_LIMIT:
                self._clear_thermal_hold(
                    f"Cleared the old {self.thermal_trip} °C hold. The GPU now reads {temperature} °C."
                )

    def _thermal_gate(self):
        if time.time() < self.thermal_until:
            return THERMAL_HOLD
        temperature = self._sample_gpu()
        with self.lock:
            if time.time() < self.thermal_until:
                return THERMAL_HOLD
            if temperature is None:
                return "GPU temperature is unavailable. Waiting for a reading."
            if self.thermal_until:
                if temperature >= REVIEW_GPU_RESUME_LIMIT:
                    return f"Research waits for the GPU to cool below {REVIEW_GPU_RESUME_LIMIT} °C."
                self._clear_thermal_hold(f"Cooldown cleared at {temperature} °C.")
            return None

    def _loop(self):
        try:
            while not self.stop.is_set():
                self.wake.clear()
                try:
                    self._update_awake()
                    if self._tick():
                        continue
                except Exception as error:   # One failed job must not stop the research thread for good.
                    self._worker_error(error)
                    self.wake.wait(WORKER_ERROR_PAUSE)
                    continue
                self.wake.wait(RESOURCE_RECHECK_SECONDS)
        finally:
            if self.keep_awake:
                set_keep_awake(False)
                self.keep_awake = False

    def _worker_error(self, error):
        """Record an unexpected error in the research thread: a line in the feed and the full traceback on disk."""
        frame = traceback.extract_tb(error.__traceback__)[-1] if error.__traceback__ else None
        where = f" in {Path(frame.filename).name}:{frame.lineno} ({frame.name})" if frame else ""
        try:
            with (self.directory / "worker-errors.log").open("a", encoding="utf-8") as log:
                log.write(f"{timestamp()}\n{''.join(traceback.format_exception(error))}\n")
        except OSError:
            pass
        try:
            with self.lock:
                self.running = False
            self.event("system", f"The research worker hit an error{where}: {type(error).__name__}: "
                                 f"{str(error)[:200]}. It will try again in {WORKER_ERROR_PAUSE // 60} minutes; "
                                 "details are in worker-errors.log in the data folder.")
        except Exception:
            pass

    def _update_awake(self):
        """Keep the laptop awake only while research can run: plugged in, unpaused and not cooling down."""
        with self.lock:
            want = (not self.paused and not self.stop.is_set() and self.health.get("ac_power") is True
                    and time.time() >= self.thermal_until and not self.cpu_cool_until)
        if want != self.keep_awake and set_keep_awake(want):
            self.keep_awake = want
            self.event("system", "Keeping the laptop awake while research runs on AC power." if want
                       else "Letting the laptop sleep normally (paused, unplugged or cooling down).")

    def _tick(self):
        if time.time() < self.thermal_until:
            self._recheck_legacy_hold()
            if time.time() < self.thermal_until:
                return
        hold = guard_reason(self._sample())
        with self.lock:
            pending = self._pending_reviews()
            manual_due = self.run_requested
            now = time.time()
            due = now >= self.next_run or manual_due
            review_ready = pending and now >= max(self.review_after, self.review_retry_at)
            busy = self.active or self.checking or self.plotting or self.reviewing
        has_work = not self.paused and (pending or due) and not busy and not read_verification(self.directory)
        if not busy and (self.thermal_until or (has_work and not hold)):
            hold = self._thermal_gate() or hold
        with self.lock:
            self.resource_hold = hold
        if not has_work or self.stop.is_set():
            return
        if hold:
            if not self._read_recent_guard(hold):
                self.event("guard", hold)
            return
        if not self.paused and not busy and self.teacher.due():
            # Network only: the teacher adds no local CPU or GPU load.
            if message := self.teacher.step(timestamp()):
                if not self._read_recent_guard(message):
                    self.event("review", message)
                self._note_ladder()
                self._export_training()
            return True
        if not self.paused and not busy and self._journal_step():
            return True
        if not self.paused and not busy and self.scout.due():
            self._scout_step()
            return True
        if not self.paused and not busy and self.judge.due() and self._judge_step():
            return True
        if not self.paused and not busy and self.teacher.enabled and self._novelty_step():
            return True
        if not self.paused and self.teacher.enabled and self.bench.due():
            self._start_bench()   # Runs in the background on the network only; the tick carries on.
        if not self.paused and not busy and self.teacher.enabled and self._report_step():
            return True
        if not self.paused and not busy and self.teacher.enabled and self._dossier_step():
            return True
        # Reviews and research jobs (map, journal) take turns on the GPU so neither starves.
        if review_ready and self.last_gpu_job != "review":
            self.last_gpu_job = "review"
            return self._review_pending(pending[0])
        if time.time() >= max(self.review_after, self.review_retry_at) and self._research_gpu_job():
            self.last_gpu_job = "research"
            return True
        if review_ready:
            self.last_gpu_job = "review"
            return self._review_pending(pending[0])
        if due:
            self._cycle()
            return True

    def _journal_context_if_due(self, gap=research.JOURNAL_INTERVAL):
        """The next entry's context once `gap` seconds have passed and something new happened, else None."""
        last = self.research.last_entry()
        if last and time.time() - datetime.fromisoformat(last["at"]).timestamp() < gap:
            return None
        context = self.research.journal_context(last["at"] if last else "", self.cycles)
        if context and (feedback := self.teacher.journal_feedback()):
            context["reviewer_feedback"] = feedback
        if context and (passages := self._passages_for(context)):
            context["evidence_passages"] = passages
        return context

    def _passages_for(self, context):
        """Full-text passages from the key papers that bear on this entry's question, for the writer to cite."""
        if not (self.meaning and self.corpus):
            return []
        import corpus

        _, embedder, reranker = self.meaning
        question = " ".join(str(part) for part in (
            {"past": "Can a single bit be received before it was sent?",
             "future": "How could a person be sent years into the future?",
             "new physics": "Which change to known physics survives real measurements?"}.get(context.get("track_this_hour"), ""),
            context.get("previous_idea", ""), context.get("previous_plan", "")) if part and part != "none")
        try:
            return corpus.passages_for_prompt(self.corpus.search(question, embedder, reranker, limit=5), words=120)
        except OSError:
            return []

    def _cloud_journal_ready(self):
        return self.teacher.enabled and time.time() >= self.journal_cloud_retry_at

    def _journal_step(self):
        """Write the journal with the Groq model, one entry after another while there is news.
        On failure OpenRouter, then Qwen, take over for 30 minutes."""
        if not self._cloud_journal_ready() or not (context := self._journal_context_if_due(research.CLOUD_JOURNAL_GAP)):
            return False
        try:
            raw, _ = self.teacher._call(research.cloud_journal_prompt(context, research.read_guidance(self.directory)),
                                        research.CLOUD_JOURNAL_SCHEMA,
                                        "journal_entry", max_tokens=4000)
            entry = research.parse_journal(research.clip_journal(raw))
        except (teacher.TeacherError, ValueError) as error:
            self.journal_cloud_retry_at = time.time() + 30 * 60
            self.event("guard", f"Groq could not write the journal ({error}) OpenRouter or Qwen will write it "
                                "for the next 30 minutes.")
            return True
        def rewrite(current, found):
            try:
                raw, _ = self.teacher._call(precheck.fix_prompt(context, current, found), research.CLOUD_JOURNAL_SCHEMA,
                                            "journal_fix", max_tokens=4000)
            except teacher.TeacherError as error:
                raise RuntimeError(str(error)) from None
            return research.parse_journal(research.clip_journal(raw))

        failed = self._failed_ideas()
        entry, note = precheck.check_and_fix(entry, rewrite, context=context, failed=failed)
        if note and not note["fixed"] and note.get("error") and not note["rounds"]:
            # The quick checks found mistakes but Groq could not be asked to fix them (usually a rate limit).
            # Saving a draft the lab knows is wrong helps no one: drop it and let Qwen write and fix the entry
            # on the GPU, which needs no Groq allowance.
            self.journal_cloud_retry_at = time.time() + 30 * 60
            self.event("guard", f"The quick checks found {len(note['remaining'])} mistake(s) in Groq's draft, but Groq "
                                f"could not fix them ({note['error'][:120]}). The draft was not saved; Qwen will write "
                                "the entry for now.")
            return True
        entry = self._self_check(entry, context, failed)
        context["written_by"] = self.teacher.model
        if note:
            context["draft_check"] = note
        saved = self.research.save_entry(timestamp(), entry, context, self.cycles)
        self._export_journal()
        self._announce_fix(note, self.teacher.model)
        self._announce_journal(saved, self.teacher.model)
        return True

    def case_summary(self):
        """The case for and against travel to the past, with the verdicts the journal has given so far."""
        import case

        with self.lock:
            agreed = {int(ref) for (ref,) in self.db.execute(
                "SELECT ref FROM teacher_checks WHERE kind='journal' AND verdict='agree'") if str(ref).isdigit()}
        return case.summary(self.research.case_assessments(agreed))

    def _self_check(self, entry, context, failed):
        """Run the draft's checks, show the writer the results, and keep one revision if it is no worse.
        The results and what changed are kept in the entry's context (self_check)."""
        import selfcheck

        try:
            results = selfcheck.preview(entry, idea_verdict)
        except (OSError, ValueError) as error:
            context["self_check"] = {"results": [], "revised": False, "error": str(error)[:200]}
            return entry
        if not results:
            return entry
        record = {"results": results, "revised": False, "changed": []}
        context["self_check"] = record
        try:
            raw, _ = self.teacher._call(selfcheck.revise_prompt(context, entry, results, precheck.FIX_PROMPT_BYTES),
                                        research.CLOUD_JOURNAL_SCHEMA, "journal_self_check", max_tokens=4000)
            revised = research.parse_journal(research.clip_journal(raw))
        except (teacher.TeacherError, ValueError) as error:
            record["error"] = str(error)[:200]
            return entry
        before = len(precheck.problems(entry, context, failed))
        after = precheck.problems(revised, context, failed)
        changed = selfcheck.changed_fields(entry, revised)
        if changed and len(after) <= before:
            record.update(revised=True, changed=changed)
            self.event("review", f"Self-check: {self.teacher.model} read its draft's own checks "
                                 f"({'; '.join(f'{r['check']}: {r['verdict']}' for r in results)}) and revised "
                                 f"{', '.join(changed)} before saving.")
            return revised
        if changed:
            record["rejected"] = after[:3]       # The revision broke a quick check; the draft is kept.
        return entry

    def _announce_fix(self, note, writer):
        if note and note.get("check_set_by_lab"):
            self.event("review", f"Check and fix: {writer}'s new-physics formula fits this hour's check, so the lab "
                                 "set idea_check to match it.")
        if note and note["problems"]:
            outcome = ("fixed it" if note["fixed"] else "could not fix all of it" if "error" not in note
                       else f"could not try a fix ({note['error']})")
            self.event("review", f"Check and fix: the quick checks found {len(note['problems'])} mistake(s) in "
                                 f"{writer}'s draft ({note['problems'][0][:140]}), and it {outcome} before saving.")

    def _announce_journal(self, saved, writer):
        added = saved["query_added"]
        self.event("review", f"{writer} wrote journal entry #{saved['id']}."
                   + (f" Next search phrase: \"{added}\"." if added else ""))
        self._run_idea_check(saved)
        self._note_ladder()

    def _cloud_research_job(self):
        """The same two jobs on OpenRouter's free model: the backup journal, or one paper to classify.
        Returns True when it did one. Any failure returns False and the local Qwen takes the job."""
        journal_ok = self.openrouter.available(journal=True)
        context = (self._journal_context_if_due(research.CLOUD_JOURNAL_GAP)
                   if journal_ok and not self._cloud_journal_ready() else None)
        paper = None if context or not self.openrouter.available() else self.research.next_paper()
        if not context and not paper:
            return False
        try:
            if context:
                self._cloud_backup_journal(context)
            else:
                raw = self.openrouter.call(research.ledger_prompt(paper, self.teacher.ledger_examples()),
                                           research.LEDGER_SCHEMA, max_tokens=600)
                row = self.research.save_proposal(timestamp(), paper, research.parse_ledger(raw))
                self._export_journal()
                flag = " It claims to avoid its obstacle, so it is marked worth reading." \
                    if row["stance"] == research.STANCES[0] else ""
                self.event("review", f"Ledger ({self.openrouter.model}): \"{row['title'][:90]}\" is about "
                                     f"{row['mechanism']} (obstacle: {row['blocker']}).{flag}")
        except (openrouter.OpenRouterError, ValueError) as error:
            self.event("guard", f"OpenRouter job failed: {str(error)[:200]} Using the local Qwen.")
            return False
        return True

    def _cloud_backup_journal(self, context):
        """Write the journal on OpenRouter when Groq is resting, with the same check-and-fix."""
        model = self.openrouter.model
        failed = self._failed_ideas()

        def write(prompt):
            raw = self.openrouter.call(prompt, research.CLOUD_JOURNAL_SCHEMA, max_tokens=4000)
            return research.parse_journal(research.clip_journal(raw))

        def rewrite(current, found):
            try:
                return write(precheck.fix_prompt(context, current, found))
            except openrouter.OpenRouterError as error:
                raise RuntimeError(str(error)) from None

        draft = write(research.cloud_journal_prompt(context, research.read_guidance(self.directory)))
        entry, note = precheck.check_and_fix(draft, rewrite, context=context, failed=failed)
        if note and not note["fixed"] and note.get("error") and not note["rounds"]:
            raise openrouter.OpenRouterError("the draft had mistakes and could not be fixed")
        context["written_by"] = model
        if note:
            context["draft_check"] = note
        saved = self.research.save_entry(timestamp(), entry, context, self.cycles)
        self._export_journal()
        self._announce_fix(note, model)
        self._announce_journal(saved, model)

    def _research_gpu_job(self):
        """Use a free slot: an hourly journal entry if one is due, otherwise classify one paper. OpenRouter
        first, the local Qwen on the GPU when it is unavailable or has used up its free allowance."""
        if self.openrouter.available(journal=True) and not self.paused and self._cloud_research_job():
            return True
        if not learning.model_status()["available"]:
            return False
        context = None
        # Qwen writes the journal only as a backup, when the Groq writer is off or resting.
        if not self._cloud_journal_ready() and time.time() >= self.gpu_skip_until["journal"]:
            context = self._journal_context_if_due()
        paper = None if context or time.time() < self.gpu_skip_until["ledger"] else self.research.next_paper()
        if not context and not paper:
            return False
        with self.lock:
            if self.paused or (busy := self._claim_gpu()):
                return False

        failed = self._failed_ideas() if context else []

        def prepare():
            if context:
                def write(text, stop):
                    # Check and fix inside the GPU job, so the guards also cover Qwen's second run.
                    raw = research.run_model(text, stop, research.JOURNAL_SCHEMA, 640, research.QWEN_JOURNAL_CTX)
                    try:
                        draft = research.parse_journal(raw)
                    except ValueError:
                        return raw
                    entry, note = precheck.check_and_fix(draft, lambda current, found: research.parse_journal(
                        research.run_model(precheck.fix_prompt(context, current, found), stop, research.JOURNAL_SCHEMA,
                                           640, research.QWEN_JOURNAL_CTX)), context=context, failed=failed)
                    if note:
                        context["draft_check"] = note
                    return json.dumps(entry)

                def finish(raw):
                    try:
                        entry = research.parse_journal(raw)
                    except ValueError as error:
                        return 422, {"ok": False, "message": str(error)}
                    saved = self.research.save_entry(timestamp(), entry, context, self.cycles)
                    self._export_journal()
                    self._announce_fix(context.get("draft_check"), "Qwen")
                    return 200, {"ok": True, "entry": saved}
                return research.journal_prompt(context), write, finish

            def finish(raw):
                try:
                    entry = research.parse_ledger(raw)
                except ValueError as error:
                    self.research.save_proposal(timestamp(), paper, None)
                    return 422, {"ok": False, "message": str(error)}
                saved = self.research.save_proposal(timestamp(), paper, entry)
                self._export_journal()
                return 200, {"ok": True, "proposal": saved}
            return (research.ledger_prompt(paper, self.teacher.ledger_examples()),
                    lambda text, stop: research.run_model(text, stop, research.LEDGER_SCHEMA, 96), finish)

        code, result = self._gpu_job(True, prepare)
        kind = "journal" if context else "ledger"
        if code == 200:
            self.gpu_failures[kind] = 0
        elif code != 409:
            self.gpu_failures[kind] += 1
            self.gpu_failure_times.append(time.time())
            if self.gpu_failures[kind] >= GPU_FAILURES_BEFORE_SKIP:
                self.gpu_failures[kind] = 0
                self.gpu_skip_until[kind] = time.time() + GPU_SKIP_SECONDS
                self.event("guard", f"The {kind} job failed {GPU_FAILURES_BEFORE_SKIP} times in a row. "
                                    f"Skipping it for {GPU_SKIP_SECONDS // 60} minutes so other GPU work can run.")
        if code != 200:
            self.review_retry_at = time.time() + RETRY_DELAY
            if not self._read_recent_guard(result["message"]):
                self.event("guard" if code == 409 else "review", f"{kind.capitalize()} job: {result['message']}")
        elif context:
            self._announce_journal(result["entry"], "Qwen")
        else:
            row = result["proposal"]
            flag = " It claims to avoid its obstacle, so it is marked worth reading." if row["stance"] == research.STANCES[0] else ""
            self.event("review", f"Ledger: \"{row['title'][:90]}\" is about {row['mechanism']} "
                                 f"(obstacle: {row['blocker']}).{flag}")
        return True

    def _scout_step(self):
        """Ask the cloud idea scout for one idea, then run it through the lab's checks like a journal idea."""
        saved = self.scout.step(timestamp(), arxiv_search=self._live_prior_work)
        if not saved:
            return
        if "error" in saved:
            if not self._read_recent_guard(saved["error"]):
                self.event("guard", saved["error"])
            return
        novelty = saved["novelty"]["idea_is_known"]
        self.event("review", f"The idea scout proposed scout idea #{saved['id']}: {saved['entry']['idea'][:160]} "
                             f"(prior-work search: {novelty}).")
        self._run_idea_check(saved, store=self.scout, label=f"scout idea #{saved['id']}",
                             origin={"scout_idea": saved["id"]})
        self._note_ladder()

    @staticmethod
    def _live_prior_work(terms):
        """Live searches for earlier work: arXiv and OpenAlex. A failed source leaves the other's results."""
        from papers import search_arxiv, search_openalex

        found = []
        for search in (search_arxiv, search_openalex):
            try:
                found += search(terms)
            except Exception:
                pass
        return found

    def _novelty_step(self):
        """Search earlier papers for one journal idea at step 3 or higher, so step 5 rests on real sources."""
        from teacher import TeacherError

        if time.time() < self.novelty_after:
            return False
        entries = {item["id"]: item for item in self.research.entries(30)}
        position = next((p for p in self.ladders() if p["source"] == "journal" and p["level"] >= 3 and not p.get("novelty")
                         and p["entry"] in entries and not entries[p["entry"]].get("novelty")), None)
        if not position:
            return False
        entry = entries[position["entry"]]["entry"]
        words = re.findall(r"[A-Za-z][A-Za-z-]{3,}", entry["idea"])
        terms = " ".join(dict.fromkeys(w.lower() for w in words))[:120]
        related = self.scout._related(terms, self._live_prior_work)
        try:
            raw, _ = self.teacher._call(
                scout.novelty_prompt(entry["idea"] + " " + str(entry.get("idea_formula", "")),
                                     [{key: p[key] for key in ("title", "year", "abstract")} for p in related]),
                scout.NOVELTY_SCHEMA, "novelty_check", model=self.teacher.checker_for(self.teacher.model))
            novelty = scout.parse_novelty(raw)
        except (TeacherError, ValueError) as error:
            self.novelty_after = time.time() + 15 * 60
            self.event("guard", f"The search of earlier papers for journal entry #{position['entry']} paused: {error}")
            return False
        novelty.update(papers_searched=len(related), related=[p["title"] for p in related][:5])
        self.research.save_novelty(position["entry"], novelty)
        self.event("review", f"Searched {len(related)} earlier papers for the idea in journal entry #{position['entry']}: "
                             f"{novelty['idea_is_known']} (closest: {novelty.get('closest_work', '')[:120]}).")
        self._note_ladder()
        return True

    def _start_bench(self):
        """Weekly hidden-answer test of the writer, with and without the lab's memory."""
        def ask(text):
            return self.teacher._call(text, reliability_bench.ANSWER_SCHEMA, "reliability_test", max_tokens=1500)[0]

        def done(result, previous):
            line = (f"Reliability test: {result['score_with']:.0%} with the lab's memory, {result['score_without']:.0%} "
                    f"without (derive {result['by_kind']['derive']['without']:.0%}, compute "
                    f"{result['by_kind']['compute']['without']:.0%}, detect {result['by_kind']['detect']['without']:.0%}, "
                    f"judge {result['by_kind']['judge']['without']:.0%}, evidence {result['by_kind']['evidence']['without']:.0%}).")
            # Contamination guard: if memory makes answers clearly worse, drop the advice learned since the last test.
            if result["score_with"] < result["score_without"] - reliability_bench.CONTAMINATION_MARGIN:
                retired = self.research.retire_advice_since(previous["at"] if previous else "")
                line += f" Memory made answers worse, so {retired} piece(s) of recent teacher advice were retired."
            self.event("review", line)

        self.event("review", "Started the weekly reliability test of the writer (hidden answers, with and without memory).")
        def passages(question):
            if not (self.meaning and self.corpus):
                return []
            import corpus

            try:
                return corpus.passages_for_prompt(self.corpus.search(question, self.meaning[1], self.meaning[2], limit=4),
                                                  words=120)
            except OSError:
                return []

        self.bench.start(ask, lambda: self.research.memory_block(count_use=False), done, timestamp(), passages)

    def _run_idea_check(self, saved, store=None, label=None, origin=None):
        """Run the calculation and the formula check chosen for an idea, and attach the outcome."""
        store = store or self.research
        label = label or f"journal entry #{saved['id']}"
        origin = origin or {"journal_entry": saved["id"]}
        entry = saved["entry"]
        tool = entry.get("idea_check")
        formula = entry.get("idea_formula", "")
        has_tool, has_formula = tool in research.IDEA_KNOBS, not research.isnone(formula)
        if research.isnone(entry.get("idea", "")) or not (has_tool or has_formula or tool in research.NEW_PHYSICS_TOOLS):
            return None
        outcome = {}
        if tool in research.NEW_PHYSICS_TOOLS:
            outcome = self._check_new_physics(formula, origin, tool)
            has_formula = False
        elif has_tool:
            args = {research.IDEA_KNOBS[tool]: entry["idea_value"]}
            code, result = self.manual_check(tool, args, origin=origin)
            check = result.get("check")
            if check:
                outcome = {"check_id": check["id"], "tool": tool, "inputs": args, "status": check["status"],
                           "verdict": idea_verdict(tool, check["data"]) if check["status"] == "pass" else "check failed",
                           "summary": text_or(check["data"].get("summary"), check["detail"][:300])}
            else:
                outcome = {"tool": tool, "inputs": args, "status": "not run",
                           "summary": f"The lab could not run this check: {result['message']}"}
        if has_formula:
            outcome["formula"] = self._check_formula(formula, origin)
            if outcome["formula"].get("verdict") == "units ok":
                outcome["derivation"] = self._check_derivation(outcome["formula"]["formula"], entry, origin)
            if not has_tool:
                outcome.update(status=outcome["formula"]["status"], verdict=outcome["formula"]["verdict"],
                               summary=outcome["formula"]["summary"])
            else:
                outcome["summary"] = f"{outcome['summary']} Formula: {outcome['formula']['summary']}"
        store.attach_idea_result(saved["id"], outcome)
        # Remember dead ends so later entries do not repeat them.
        idea = " ".join(entry.get("idea", "").split())[:160]
        blocked = outcome.get("verdict") in ("ruled out", "beyond today")
        if blocked or outcome.get("formula", {}).get("verdict") == "ruled out":
            reason = outcome["summary"] if blocked else outcome.get("formula", {}).get("summary")
            from experiments import tool_digest

            tool_name = "formula_check" if not blocked else outcome.get("tool")
            check_id = outcome.get("check_id") if blocked else outcome.get("formula", {}).get("check_id")
            self.research.add_memory("dead end", f"{idea} Ruled out: {reason}", label, timestamp(), tool=tool_name,
                                     check_id=check_id, digest=tool_digest(tool_name))
        self.event("test", f"Tested the idea from {label}: {outcome['summary']}")
        self._export_journal()
        return outcome

    def _check_new_physics(self, formula, origin, tool=research.NEW_PHYSICS):
        """Test a proposed change to the clock law (future) or the Casimir law (past) against real measurements,
        and save it in the calculation log."""
        from experiments import run_negative_energy_check, run_new_physics_check

        with self.lock:
            if self.thermal_until or self.stop.is_set():
                return {"tool": tool, "status": "not run",
                        "summary": "The new-physics check waits while the lab cools down."}
        past = tool == research.NEW_PHYSICS_PAST
        result = (run_negative_energy_check if past else run_new_physics_check)(formula)
        data = result.get("data", {})
        summary = text_or(data.get("summary"), result["detail"])
        name = "negative_energy_check" if past else "new_physics_check"
        check_id = self.record_cycle({"name": name, "status": result["status"], "data": data}, summary,
                                     {"inputs": {"formula": data.get("formula", formula)}, "result": data, **origin},
                                     manual=True)
        readable = data.get("verdict") not in (None, "unreadable") and data.get("units_ok") is not False
        verdict = data.get("verdict") if result["status"] == "pass" else "check failed"
        return {"check_id": check_id, "tool": tool, "inputs": {"formula": formula}, "status": result["status"],
                "verdict": verdict, "summary": summary, "k_max": data.get("k_max"), "prediction": data.get("prediction"),
                "experiments": data.get("experiments", []),
                "formula": {"formula": data.get("formula", formula), "status": "pass" if readable else "fail",
                            "verdict": "units ok" if readable else "ruled out", "summary": summary if not readable else
                            "Units are consistent and k is a pure number."}}

    def _check_formula(self, formula, origin):
        """Check units and sanity of Qwen's formula in the sandbox and save it in the calculation log."""
        from experiments import run_formula_check

        with self.lock:
            if self.thermal_until or self.stop.is_set():
                return {"formula": formula, "status": "not run", "verdict": "not run",
                        "summary": "The formula check waits while the lab cools down."}
        result = run_formula_check(formula)
        data = result.get("data", {})
        summary = text_or(data.get("summary"), result["detail"])
        record = {"name": "formula_check", "status": result["status"], "data": data}
        check_id = self.record_cycle(record, summary, {"inputs": {"formula": data.get("formula", formula)},
                                                       "result": data, **origin}, manual=True)
        return {"formula": data.get("formula", formula), "status": result["status"], "check_id": check_id,
                "verdict": data.get("verdict", "ruled out"), "scaling": data.get("scaling", {}), "summary": summary}

    def _failed_ideas(self, limit=200):
        """Journal and scout ideas whose calculation failed on physics grounds, for the repeat check."""
        return precheck.failed_ideas(self.research.entries(limit) + self.scout.entries(limit))

    def _check_derivation(self, formula, entry, origin):
        """Check the idea's short derivation and limit in the sandbox and save it in the calculation log."""
        from experiments import run_derivation_steps

        result = run_derivation_steps(formula, entry.get("idea_derivation"), entry.get("idea_limit"))
        data = result.get("data", {})
        summary = text_or(data.get("summary"), result["detail"])
        check_id = self.record_cycle({"name": "derivation_steps", "status": result["status"], "data": data}, summary,
                                     {"inputs": {"formula": formula, "derivation": entry.get("idea_derivation"),
                                                 "limit": entry.get("idea_limit")}, "result": data, **origin}, manual=True)
        return {"status": result["status"], "check_id": check_id, "verdict": data.get("verdict", "does not follow"),
                "summary": summary}

    def _ladder_items(self, limit=30):
        """(item, teacher verdict, prior-work search, Gemini verdict) for journal ideas and scout ideas."""
        journal_checks, scout_checks = self.teacher.journal_results("journal"), self.teacher.journal_results("scout")
        verdicts = self.judge.results() if self.judge.enabled else {}

        def gemini(source, item_id):
            return verdicts.get((source, item_id), {"pending": True}) if self.judge.enabled else None

        items = [(item, journal_checks.get(item["id"]), item.get("novelty"), gemini("journal", item["id"]))
                 for item in self.research.entries(limit)]
        items += [(item, scout_checks.get(item["id"]), item["novelty"], gemini("scout", item["id"]))
                  for item in self.scout.entries(limit)]
        return items

    def ladders(self, limit=30):
        """Each idea's place on the plain-language ladder, newest first."""
        rows = [position for item, verdict, novelty, second in self._ladder_items(limit)
                if (position := ladder.climb(item, verdict, novelty, second))]
        return sorted(rows, key=lambda row: str(row.get("at") or ""), reverse=True)

    def request_dossier(self, request):
        """Queue a full evidence dossier for one idea on the ladder; ideas at step 5 get one automatically."""
        source, ref = request.get("source"), request.get("id")
        if source not in ("journal", "scout") or not learning.positive_id(ref):
            return 400, {"ok": False, "message": "Choose an idea on the ladder."}
        if not self.teacher.enabled:
            return 409, {"ok": False, "message": "Dossiers are written by the Groq model: add groq-key.txt first."}
        if not any(row["source"] == source and row["entry"] == ref for row in self.ladders()):
            return 404, {"ok": False, "message": "That idea is not on the ladder."}
        if self.dossiers.has(source, ref):
            return 409, {"ok": False, "message": "This idea already has a dossier, finished or being written."}
        self.dossiers.request(source, ref, timestamp())
        self.wake.set()
        hours = len(dossier.CHAPTERS) * dossier.CHAPTER_GAP / 3600
        return 202, {"ok": True, "message": f"Dossier queued. It is written one chapter at a time, about "
                                            f"{hours:.0f} hours in all, so the journal keeps its share of the free allowance."}

    def _dossier_step(self):
        """One piece of work on an evidence dossier: gather the evidence, write one chapter, review, or render."""
        if time.time() < self.dossier_after:
            return False
        if any(time.time() < until for until in self.teacher.key_blocked):
            return False      # A Groq key is resting after a rate limit: the journal and its fixes come first.
        row = self.dossiers.unfinished()
        return self._advance_dossier(row) if row else self._start_dossier()

    def _start_dossier(self):
        wanted = self.dossiers.pending()
        items = {(position["source"], item["id"]): (position, item, verdict, novelty, second)
                 for item, verdict, novelty, second in self._ladder_items(60)
                 if (position := ladder.climb(item, verdict, novelty, second))}
        for (source, ref), (position, *_rest) in items.items():
            if position["level"] >= dossier.DOSSIER_LEVEL and not self.dossiers.has(source, ref) \
                    and (source, ref) not in wanted:
                wanted.append((source, ref))
        if not wanted:
            return False
        source, ref = wanted[0]
        if (source, ref) not in items:
            self.dossiers.drop_request(source, ref)
            return True
        position, item, verdict, novelty, second = items[(source, ref)]
        self.event("review", f"Gathering evidence for a dossier on {position['label']}: calculator sweep, "
                             "earlier work, full-text passages and confirmed references.")
        evidence = self._dossier_evidence(position, item, verdict, novelty, second)
        self.dossiers.start(source, ref, position["level"], position.get("track") or "past", evidence, timestamp())
        self.dossier_after = time.time() + 60
        sweep_rows = len((evidence.get("sweep") or {}).get("rows", []))
        self.event("review", f"Started an evidence dossier for {position['label']}: {sweep_rows} sweep point(s), "
                             f"{len(evidence['_sources'])} confirmed source(s), {len(evidence['_passages'])} passage(s). "
                             f"{len(dossier.CHAPTERS)} chapters follow, one about every "
                             f"{dossier.CHAPTER_GAP // 60} minutes.")
        return True

    def _dossier_evidence(self, position, item, verdict, novelty, second):
        """Everything the lab knows about one idea, gathered by code before any chapter is written."""
        import case
        import experiments

        entry = item.get("entry") or {}
        result = item.get("idea_result") or {}
        tool = result.get("tool")
        knob = research.IDEA_KNOBS.get(tool)
        table = None
        if knob and tool in experiments._TOOLS:
            table = dossier.sweep(tool, knob, (result.get("inputs") or {}).get(knob, entry.get("idea_value")),
                                  experiments.run_experiment, idea_verdict)
        related = self.scout._related(position["idea"][:160], self._live_prior_work)
        passages = []
        if self.meaning and self.corpus:
            _, embedder, reranker = self.meaning
            try:
                passages = self.corpus.search(f"{position['idea']} {position.get('formula') or ''}"[:500],
                                              embedder, reranker, limit=8)
            except OSError:
                passages = []
        judge_result = second if second and not second.get("pending") else None
        sources, rejected = report.verify(dossier.source_candidates(tool, related, judge_result, passages),
                                          limit=dossier.MAX_SOURCES)
        later = []
        if position["source"] == "journal":
            with self.lock:
                rows = self.db.execute("SELECT id, entry FROM journal WHERE json_extract(context, '$.previous_idea_entry') = ? "
                                       "ORDER BY id", (item["id"],)).fetchall()
            for later_id, raw in rows:
                later_entry = json.loads(raw)
                later.append({"entry": later_id, "verdict": later_entry.get("previous_idea_verdict", ""),
                              "learned": str(later_entry.get("learned", ""))[:400]})
        pick = lambda data, keys: {key: data.get(key) for key in keys if data and data.get(key) is not None}
        context = item.get("context") or {}
        # The computed numbers for the idea's own case, and every input the calculator used, defaults included
        # (for example the black-hole mass, which the idea cannot set). Chapters must take their numbers from here.
        calculated, inputs_used = {}, dict(result.get("inputs") or {})
        if knob and tool in experiments._TOOLS:
            inputs_used = {**{key: field["default"] for key, field in experiments._TOOLS[tool][3].items()}, **inputs_used}
            data = experiments.run_experiment(tool, {knob: inputs_used.get(knob)}).get("data") or {}
            calculated = {key: value for key, value in data.items()
                          if isinstance(value, (int, float)) and not isinstance(value, bool)}
        return {
            "calculated_results": calculated, "calculator_inputs_used": inputs_used,
            "idea": position["idea"], "track": position.get("track") or "past",
            "proposed_by": ("the idea scout (gpt-oss-120b)" if position["source"] == "scout"
                            else f"the journal writer ({context.get('written_by') or 'gpt-oss-120b or Qwen3 4B'})"),
            "formula": position.get("formula"), "derivation": entry.get("idea_derivation"),
            "limit": entry.get("idea_limit"), "how_it_could_be_ruled_out": entry.get("idea_test"),
            "writer_reasoning": entry.get("learned"),
            "formula_check": (result.get("formula") or {}).get("summary"),
            "derivation_check": (result.get("derivation") or {}).get("summary"),
            "calculator": tool, "inputs": result.get("inputs"), "verdict": result.get("verdict"),
            "calculation": result.get("summary"), "k_max": result.get("k_max"), "prediction": result.get("prediction"),
            "sweep": table, "bounds": result.get("experiments"),
            # Only the reviewers' verdicts. Their free-text comments are unchecked model text, and a wrong number in
            # them was copied into the trial dossier as fact; the dossier gets its own independent review instead.
            "checker_review": pick(verdict, ("idea_holds", "idea_is_known", "verdict")),
            "judge_review": pick(judge_result, ("idea_holds", "idea_is_known", "closest_work")),
            "prior_work_search": novelty,
            "related_papers": [{key: paper.get(key) for key in ("title", "year", "abstract")} for paper in related[:8]],
            "later_journal_verdicts": later,
            "case_against": [pick(arg, ("name", "claim", "standing", "assumptions")) for arg in case.AGAINST],
            "case_for": [pick(arg, ("name", "claim", "standing")) for arg in case.FOR],
            "ladder": {"step": position["level"], "of": 8, "status": position["status"]},
            "rejected_sources": len(rejected),
            "_sources": sources, "_passages": dossier.number_passages(passages, sources),
        }

    def _advance_dossier(self, row):
        from teacher import TeacherError

        checker = self.teacher.checker_for(self.teacher.model)

        def write(prompt):
            return self.teacher._call(prompt, dossier.CHAPTER_SCHEMA, "dossier_chapter", max_tokens=8000)[0]

        def review(prompt):
            return self.teacher._call(prompt, dossier.REVIEW_SCHEMA, "dossier_review", max_tokens=6000, model=checker)[0]

        label = f"{'scout idea' if row['source'] == 'scout' else 'journal entry'} #{row['ref']}"
        try:
            done = self.dossiers.advance(row, write, review, f"{self.teacher.model} (Groq)", f"{checker} (Groq)")
        except (TeacherError, dossier.DossierError, report.ReportError, OSError, ValueError) as error:
            gave_up = self.dossiers.failed_once(row)
            self.dossier_after = time.time() + dossier.RETRY_GAP
            self.dossiers.status = f"Dossier paused: {str(error)[:160]}"
            self.event("guard", f"Evidence dossier for {label} " + ("stopped after repeated failures: " if gave_up
                                                                    else "will retry in an hour: ") + str(error)[:200])
            return True
        finished = done.startswith("the documents")
        gap = dossier.REVIEW_GAP if done.startswith(("review part", "the independent review")) else dossier.CHAPTER_GAP
        self.dossier_after = time.time() + (0 if finished else gap)
        self.dossiers.status = f"Last dossier step at {timestamp()[11:16]} UTC: {done}."
        self.event("review", f"Evidence dossier for {label}: wrote {done}.")
        return True

    def request_report(self, request):
        """Queue an evidence report for one idea on the ladder (the worker writes it in the background)."""
        source, ref = request.get("source"), request.get("id")
        if source not in ("journal", "scout") or not learning.positive_id(ref):
            return 400, {"ok": False, "message": "Choose an idea on the ladder."}
        if not self.teacher.enabled:
            return 409, {"ok": False, "message": "Reports are written by the Groq model: add groq-key.txt first."}
        if not any(row["source"] == source and row["entry"] == ref for row in self.ladders()):
            return 404, {"ok": False, "message": "That idea is not on the ladder."}
        self.reports.request(source, ref, timestamp())
        self.wake.set()
        return 202, {"ok": True, "message": "Report queued. Checking references and writing takes a few minutes."}

    def _report_step(self):
        """Write one requested report, or one automatic report for an idea that reached step 4 or higher."""
        if time.time() < self.report_retry_at:
            return False
        wanted = self.reports.pending()
        items = {(position["source"], item["id"]): (position, item, verdict, second)
                 for item, verdict, novelty, second in self._ladder_items(30)
                 if (position := ladder.climb(item, verdict, novelty, second))}
        for (source, ref), (position, _, _, _) in items.items():
            if position["level"] >= report.AUTO_LEVEL and not self.reports.has_report(source, ref, position["level"]):
                wanted.append((source, ref))
        if not wanted:
            return False
        source, ref = wanted[0]
        self.reports.done(source, ref)
        if (source, ref) not in items:
            return True
        position, item, verdict, second = items[(source, ref)]
        library = self.scout._related(position["idea"][:160], None)
        with self.lock:
            ids = {row[1]: row[0] for row in self.db.execute("SELECT id, json_extract(json,'$.title') FROM papers")}
        library = [{**paper, "id": ids.get(paper.get("title"), "")} for paper in library]

        def groq(prompt):
            raw, _ = self.teacher._call(prompt, report.WRITER_SCHEMA, "evidence_report", max_tokens=8000)
            return raw

        def gemini(prompt):
            reply = self.judge._call(prompt + "\nReply with ONLY the JSON object.", search=False)
            return "".join(part.get("text", "") for part in reply["candidates"][0]["content"]["parts"])

        writers = [(f"{self.teacher.model} (Groq)", groq)]
        if self.judge.enabled:
            writers.append((f"{self.judge.model} (Gemini)", gemini))
        judge_result = second if second and not second.get("pending") else None
        try:
            row = self.reports.write(position, item, verdict, judge_result, library, writers, timestamp())
        except (report.ReportError, OSError) as error:
            self.reports.status = f"Report failed: {error}"
            self.report_retry_at = time.time() + 30 * 60
            self.event("guard", f"Evidence report for {position['label']} failed: {error}")
            return True
        self.reports.status = f"Last report at {row['at'][11:16]} UTC."
        self.event("review", f"Wrote an evidence report for {position['label']} (step {row['level']} of 8, "
                             f"{row['sources']} confirmed references, written by {row['writer']}).")
        return True

    def _judge_step(self):
        """Send one idea at step 3 or higher that Gemini has not judged yet for an independent second opinion."""
        for item, verdict, novelty, second in self._ladder_items(30):
            position = ladder.climb(item, verdict, novelty, second)
            if not position or position["level"] < 3 or not (second or {}).get("pending"):
                continue
            related = item.get("related") or self.scout._related(position["idea"][:160], None)
            related = [{key: paper.get(key) for key in ("title", "year", "abstract")} for paper in related]
            result = self.judge.judge(position["source"], position, item, verdict, timestamp(), related)
            if isinstance(result, str):
                if not self._read_recent_guard(result):
                    self.event("guard", f"Gemini judge: {result}")
            else:
                holds = "holds up" if result["idea_holds"] == "yes" else "has a problem"
                searched = f"{len(result['sources'])} web sources" if result["searched"] else "without Google Search"
                self.event("review", f"The Gemini judge says the idea in {position['label']} {holds} and is "
                                     f"{result['idea_is_known']} ({searched}).")
                self._note_ladder()
            return True
        self.judge.idle()
        return False

    def _note_ladder(self):
        """Announce an idea reaching step 5 once, and save a plain summary someone can send to a physicist."""
        announced = {str(key) for key in self._read("ladder_announced", [])}
        for item, verdict, novelty, second in self._ladder_items(30):
            position = ladder.climb(item, verdict, novelty, second)
            key = f"{position['source']}-{item['id']}" if position else None
            if not position or not position["worth_showing"] or key in announced:
                continue
            folder = self.directory / "worth-showing"
            try:
                folder.mkdir(exist_ok=True)
                (folder / f"idea-{key}.md").write_text(ladder.plain_summary(position, item, verdict), encoding="utf-8")
            except OSError:
                pass
            announced.add(key)
            self._write(ladder_announced=sorted(announced))
            self.event("review", f"The idea in {position['label']} reached step 5 of 8 (might be new). "
                                 "It is worth showing a physicist; it is not a discovery.")

    def results(self):
        """The measured results: the ablation (with the plain baseline), the harness rounds, and the hidden-answer
        benchmark. Results files are opened read-only; nothing here starts an experiment."""
        out = {"ablation": None, "harness": [], "bench": self.bench.summary(limit=20)["runs"]}
        for name, read in (("ablation.sqlite3", self._ablation_results), ("harness.sqlite3", self._harness_results)):
            path = self.directory / name
            if path.is_file():
                try:
                    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
                        read(db, out)
                except sqlite3.Error:
                    pass                      # A results file that is being created, or from an older version.
        return out

    @staticmethod
    def _ablation_results(db, out):
        report = ablation.report(db)
        out["ablation"] = report if report["contexts"] else None

    @staticmethod
    def _harness_results(db, out):
        for round_id, status, report, at in db.execute("SELECT id, status, report, at FROM rounds ORDER BY id"):
            report = json.loads(report) if report else {}
            side = lambda key: {k: (report.get(key) or {}).get(k) for k in ("mean_score", "empty_share", "drafts")}
            out["harness"].append({
                "round": round_id, "status": status, "at": at, "reasons": report.get("reasons", []),
                "situations": report.get("situations"), "mean_drop": report.get("mean_drop"),
                "lower_95": report.get("lower_95"), "current": side("current"), "candidate": side("candidate"),
                "guidance": report.get("composed_text")})

    def _papers_waiting(self, now):
        """Whether any paper waits for the map. Finding out scans the whole library (seconds with 20,000+ papers), and
        the dashboard asks every few seconds, so the answer is kept for ten minutes."""
        at, waiting = getattr(self, "_papers_waiting_cache", (0.0, False))
        if now - at > 600:
            waiting = self.research.next_paper() is not None
            self._papers_waiting_cache = (now, waiting)
        return waiting

    def health_report(self):
        """Plain warnings about anything stuck, so problems show up in minutes rather than the next morning."""
        now = time.time()
        report = []

        def ago(at):
            return now - datetime.fromisoformat(at).timestamp() if at else None

        with self.lock:
            last_event = self.db.execute("SELECT at FROM events ORDER BY id DESC LIMIT 1").fetchone()
            last_journal = self.db.execute("SELECT max(at) FROM journal").fetchone()[0]
            last_map = self.db.execute("SELECT max(at) FROM proposals").fetchone()[0]
            # Count real GPU job failures, not events whose text happens to say "could not" or "failed"
            # (check-and-fix messages said that and set this warning off).
            self.gpu_failure_times = [at for at in self.gpu_failure_times if at > now - 3600]
            gpu_failures = len(self.gpu_failure_times)
            paused, cooling = self.paused, bool(self.thermal_until or self.cpu_cool_until)
        if paused:
            report.append({"level": "info", "text": "Paused by you. Nothing runs until you press Resume."})
        if cooling:
            report.append({"level": "info", "text": "Cooling down. Research resumes by itself when the laptop is cool."})
        if self.health.get("ac_power") is False:
            report.append({"level": "info", "text": "On battery. Research waits for AC power."})
        active = not paused and not cooling and self.health.get("ac_power") is not False
        if active and last_event and ago(last_event[0]) > 15 * 60:
            report.append({"level": "warn", "text": f"No activity for {int(ago(last_event[0]) // 60)} minutes. "
                                                    "The worker may be stuck."})
        if active and (ago(last_journal) or 0) > 3 * 3600:
            report.append({"level": "warn", "text": f"No journal entry for {int(ago(last_journal) // 3600)} hours."})
        if active and (ago(last_map) or 0) > 2 * 3600 and self._papers_waiting(now):
            report.append({"level": "warn", "text": f"Papers are waiting, but nothing was added to the map for "
                                                    f"{int(ago(last_map) // 3600)} hours."})
        if gpu_failures >= 3:
            report.append({"level": "warn", "text": f"{gpu_failures} GPU jobs failed in the last hour."})
        for kind, until in self.gpu_skip_until.items():
            if until > now:
                report.append({"level": "warn", "text": f"The {kind} job is skipped until {timestamp(until)[11:16]} UTC "
                                                        "after repeated failures."})
        if self.teacher.enabled and "resting" in self.teacher.status:
            report.append({"level": "warn", "text": "Teacher check: " + self.teacher.status})
        top = ladder.best(self.ladders(30))
        if top and top["worth_showing"]:
            report.append({"level": "info", "text": f"The idea in {top['label']} reached step 5 of 8: "
                                                    "worth showing a physicist. It is not a discovery."})
        if not any(item["level"] == "warn" for item in report):
            report.insert(0, {"level": "ok", "text": "Everything is running normally."})
        return report

    def _export_journal(self):
        try:
            self.research.export(self.journal_path, notebook_text)
        except OSError as error:
            print(f"Journal export failed: {error!r}", file=sys.stderr, flush=True)
        self._export_training()

    def _export_training(self):
        """Save the work that passed every check as training examples for a later Qwen fine-tune."""
        try:
            summary = training.export(self.db, self.lock, self.directory)
        except (OSError, ValueError, sqlite3.Error) as error:
            print(f"Training export failed: {error!r}", file=sys.stderr, flush=True)
            return
        before, self.training = self.training, summary
        if before and summary["journal"] > before["journal"]:
            self.event("review", f"Saved a new Qwen training example: {summary['journal']} journal and "
                                 f"{summary['ledger']} map examples so far (goal {summary['goal']}).")

    def _already_reviewed(self, check_id):
        """True when Qwen already reviewed a check of the same tool with the same inputs."""
        with self.lock:
            return self.db.execute(
                "SELECT 1 FROM reviews r JOIN tests t ON t.id=r.check_id JOIN tests c ON c.id=? "
                "WHERE t.name=c.name AND json_extract(t.data,'$.inputs') IS json_extract(c.data,'$.inputs') LIMIT 1",
                (check_id,)).fetchone() is not None

    def _review_pending(self, check_id):
        with self.lock:
            saved = self.db.execute("SELECT 1 FROM reviews WHERE check_id=? LIMIT 1", (check_id,)).fetchone()
            if saved or self._already_reviewed(check_id):
                self._write(pending_review=self._pending_reviews()[1:])
                return True
            if time.time() < self.review_after:
                return
        focus = "Identify one assumption and propose a falsifiable follow-up with a measurable result."
        code, result = self.review_check(check_id, focus, automatic=True)
        if code == 409:
            self.review_retry_at = time.time() + RETRY_DELAY
            if not self._read_recent_guard(result["message"]):
                self.event("guard", result["message"])
            return True
        with self.lock:
            self._write(pending_review=self._pending_reviews()[1:])
        if code == 200:
            writer = result.get("writer", "Qwen")
            self.event("review", f"{writer} drafted a skeptical review of check #{check_id} in Learning.")
        else:
            self.event("review", f"Check #{check_id} is archived. Review: {result['message']}")
        return True

    def _read_recent_guard(self, text):
        with self.lock:
            last = self.db.execute("SELECT kind,text FROM events ORDER BY id DESC LIMIT 1").fetchone()
        return last is not None and (last["kind"], last["text"]) == ("guard", text)

    def _phase(self, phase):
        with self.lock:
            self.phase = phase

    def _cycle(self):
        with self.lock:
            if self.paused or self.stop.is_set() or self.plotting or self.checking or self.reviewing or self.thermal_until:
                return
            self.cancel_cycle.clear()
            self.run_requested = False
            self.active = True
            topic = TOPICS[self.cycles % len(TOPICS)]
            query, compact, tool = topic.query, topic.search, topic.tool
            # Every other cycle searches a phrase from the exploration pool instead of the topic's fixed query.
            explore = self.research.next_query() if self.cycles % 2 else None
        tested = False
        try:
            from experiments import run_experiment, validate_experiment
            from papers import (fetch_abstracts, search_arxiv, search_openalex, search_papers,
                                search_semantic_scholar, seed_papers)

            self._phase("Literature · Searching public physics papers")
            label = f"exploration phrase \"{explore}\"" if explore else query
            self.event("search", f"Searching Crossref, arXiv, OpenAlex and Semantic Scholar for {label}.")
            recent = bool((self.cycles // len(TOPICS)) % 2)
            sources = (("Crossref", search_papers, explore or query), ("arXiv", search_arxiv, explore or compact),
                       ("OpenAlex", search_openalex, explore or compact),
                       ("Semantic Scholar", search_semantic_scholar, explore or compact))
            with ThreadPoolExecutor(max_workers=len(sources), thread_name_prefix="literature") as pool:
                searches = [(name, pool.submit(search, search_query, recent=recent)) for name, search, search_query in sources]
                batches = [(name, future.result()) for name, future in searches]
            found = [
                {"provider": name, "evidence_kind": "abstract" if paper.get("abstract") else "metadata_only", **paper}
                for name, papers in batches for paper in papers
            ]
            with self.lock:
                known = {row[0]: json.loads(row[1]) for row in self.db.execute("SELECT id,json FROM papers")}
                previously_seen = set(known)
                with self.db:
                    for paper in [{**p, "evidence_kind": "curated summary"} for p in seed_papers()] + found:
                        old = known.get(paper["id"], {})
                        if old.get("abstract") and (not paper.get("abstract") or paper["evidence_kind"] == "curated summary"):
                            continue
                        known[paper["id"]] = paper
                        self.db.execute("INSERT INTO papers VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET json=excluded.json,fetched_at=excluded.fetched_at",
                                        (paper["id"], json.dumps(paper), time.time()))
                all_papers = [json.loads(row[0]) for row in self.db.execute("SELECT json FROM papers")]
            filled = self._fill_abstracts(all_papers, fetch_abstracts)
            if filled:
                self.event("search", f"Filled in {filled} missing abstract{'s' if filled != 1 else ''} from OpenAlex.")
            evidence = self._search_library(query, all_papers)
            for paper in evidence:
                original_record = known.get(paper["id"], {})
                paper.update({key: original_record[key] for key in ("evidence_kind", "provider", "provider_id") if key in original_record})
            with self.lock:
                self.ranked = evidence
                self._write(ranked=evidence)
            new_count = len({paper["id"] for paper in found} - previously_seen)
            counts = ", ".join(f"{name} {len(papers)}" for name, papers in batches)
            self.event("search", f"Ranked {len(evidence)} papers from the local library. Results by source: {counts}. Added {new_count} records to the project.")
            if explore and found and self.research.record_query(explore, new_count):
                self.event("search", f"Retired the phrase \"{explore}\" after {research.DRY_RUNS_TO_RETIRE} searches with no new papers.")
            if not found:
                self.event("system", "No live records were returned on this scan. Cached papers are available for this cycle.")
            if self._cancelled():
                return
            if not self._wait_for_calculation_resources():
                return
            self._phase("Physics and hypothesis · Choosing a prediction and comparison case")
            inputs = validate_experiment(tool, topic.control if recent else topic.case)
            self.event("hypothesis", topic.prediction)
            cached = self._cached_answer(tool, inputs)
            if cached:
                answer, cached_from = cached
                self._phase("Simulation · Reusing a saved result for identical inputs")
                self.event("test", f"Reused check #{cached_from}: same tool, inputs, and calculator code. No sandbox run needed.")
            else:
                cached_from = None
                self._phase("Simulation · Running a bounded sandbox calculation")
                answer = run_experiment(tool, inputs)
            if self._cancelled():
                return
            self._phase("Verification · Comparing the result with a separate reference")
            verification = verify_case(tool, inputs, answer)
            if not verification["passed"]:
                answer["status"] = "fail"
            detail = describe_check(answer)
            detail += " " + verification["summary"]
            outcome = "passed" if answer["status"] == "pass" else "failed"
            note = f"The scheduled calculation {outcome}. The library ranked {len(evidence)} relevant records for this topic."
            self.event("note", note)
            provenance = {
                "query": query, **({"search_query": explore} if explore else {}),
                "result": answer.get("data", {}), "note": note,
                "answer_detail": answer["detail"], "calculator": calculator_digest(),
                **({"cached_from": cached_from} if cached_from else {}),
                "inputs": inputs, "prediction": topic.prediction, "verification": verification,
                "prior_research": self.recall(query),
                "retrieval": {name: len(papers) for name, papers in batches},
                "sources": [{**p, "abstract": p.get("abstract", "")[:310]} for p in evidence[:3]],
            }
            self._phase("Archive · Saving sources, inputs, and results")
            self.record_cycle(answer, detail, provenance, retry_delay=CYCLE_INTERVAL if found else RETRY_DELAY)
            tested = True
            self._sample_gpu()
            self._export_or_report()
        except Exception as error:
            self.event("system", f"Cycle interrupted ({type(error).__name__}). Saved evidence will be available for the retry.")
            print(f"Cycle interrupted: {error!r}", file=sys.stderr, flush=True)
        finally:
            with self.lock:
                self.active = False
                self.phase = "Waiting for the next research cycle"
                if not tested:
                    self.next_run = time.time() + RETRY_DELAY
                    self._write(next_run=self.next_run)

    def _cached_answer(self, tool, inputs):
        """Return a recent scheduled pass with identical inputs and calculator code, if any."""
        cutoff = timestamp(time.time() - CACHE_MAX_AGE)
        with self.lock:
            rows = self.db.execute(
                "SELECT id,data FROM tests WHERE name=? AND status='pass' AND at>=? "
                "AND json_extract(data,'$.calculator')=? AND json_extract(data,'$.cached_from') IS NULL "
                "ORDER BY id DESC LIMIT 20",
                (tool, cutoff, calculator_digest()),
            ).fetchall()
        for row in rows:
            data = json.loads(row["data"])
            if data.get("inputs") == inputs and isinstance(data.get("answer_detail"), str) and data.get("result"):
                return {"name": tool, "status": "pass", "detail": data["answer_detail"], "data": data["result"]}, row["id"]
        return None

    def _wait_for_calculation_resources(self):
        while not self._cancelled():
            hold = guard_reason(self._sample()) or self._thermal_gate()
            with self.lock:
                self.resource_hold = hold
            if not hold:
                return not self._cancelled()
            if not self._read_recent_guard(hold):
                self.event("guard", hold)
            if self.thermal_until:
                return False
            self.wake.wait(RESOURCE_RECHECK_SECONDS)
            self.wake.clear()
        return False

    def _cancelled(self):
        return self.cancel_cycle.is_set() or self.stop.is_set() or bool(read_verification(self.directory))


def build_server(lab, port):
    class Handler(BaseHTTPRequestHandler):
        def _local(self):
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")

        def _reply(self, code, content_type, content, policy=None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", policy or "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _json(self, code, result):
            self._reply(code, "application/json; charset=utf-8", json.dumps(result, allow_nan=False).encode("utf-8"))

        def do_GET(self):
            if not self._local():
                return self._json(403, {"ok": False, "message": "Local requests only."})
            url = urlsplit(self.path)
            path = url.path
            if path == "/api/state":
                return self._json(200, lab.snapshot())
            if path == "/api/results":
                return self._json(200, lab.results())
            if path == "/api/sources":
                params = parse_qs(url.query)
                try:
                    offset = int(params.get("offset", ["0"])[0])
                    if not 0 <= offset <= 2**31 - 1:
                        raise ValueError
                except ValueError:
                    return self._json(400, {"message": "Invalid source page."})
                return self._json(200, lab.source_archive(params.get("q", [""])[0].strip()[:160], offset))
            if path == "/api/checks":
                before = parse_qs(url.query).get("before", [""])[0]
                if not re.fullmatch(r"[1-9][0-9]{0,18}", before) or int(before) > 2**63 - 1:
                    return self._json(400, {"message": "Invalid check page."})
                return self._json(200, lab.earlier_checks(int(before)))
            if plot := re.fullmatch(r"/api/plots/([1-9][0-9]{0,18})\.png", path):
                if png := lab.plot_bytes(int(plot[1])):
                    return self._reply(200, "image/png", png)
                return self._json(404, {"ok": False, "message": "This figure has not been drawn."})
            if path == "/report.css":
                try:
                    return self._reply(200, "text/css; charset=utf-8", (ROOT / "web" / "report.css").read_bytes())
                except OSError:
                    return self._json(404, {"ok": False, "message": "Not found."})
            if found := re.fullmatch(r"/reports/((?:journal|scout)-[0-9]{1,9}-step[1-8]-[0-9]{8}-[0-9]{6})\.(docx|html)", path):
                file = lab.reports.folder / f"{found[1]}.{found[2]}"
                if file.is_file():
                    kind = ("application/vnd.openxmlformats-officedocument.wordprocessingml.document" if found[2] == "docx"
                            else "text/html; charset=utf-8")
                    return self._reply(200, kind, file.read_bytes())
                return self._json(404, {"ok": False, "message": "This report is not available."})
            if found := re.fullmatch(r"/dossiers/(dossier-(?:journal|scout)-[0-9]{1,9}-[0-9]{8}-[0-9]{6})\.(docx|html)", path):
                file = lab.dossiers.folder / f"{found[1]}.{found[2]}"
                if file.is_file():
                    if found[2] == "docx":
                        return self._reply(200, "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                           file.read_bytes())
                    return self._reply(200, "text/html; charset=utf-8", file.read_bytes(), policy=dossier.PAGE_POLICY)
                return self._json(404, {"ok": False, "message": "This dossier is not available."})
            if path == "/research-memory.md":
                if lab.notebook.is_file():
                    return self._reply(200, "text/plain; charset=utf-8", lab.notebook.read_bytes())
                return self._json(404, {"ok": False, "message": "The research notebook is not available yet."})
            if font := re.fullmatch(r"/fonts/(Lumina(?:Sans|Mono)-(?:Regular|Medium|SemiBold)\.woff2)", path):
                try:
                    return self._reply(200, "font/woff2", (ROOT / "web" / "fonts" / font[1]).read_bytes())
                except OSError:
                    return self._json(404, {"ok": False, "message": "Font not found."})
            files = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"), "/app.js": ("app.js", "text/javascript")}
            asset = files.get(path)
            if asset:
                try:
                    return self._reply(200, asset[1] + "; charset=utf-8", (ROOT / "web" / asset[0]).read_bytes())
                except OSError:
                    pass
            return self._json(404, {"ok": False, "message": "Page not found."})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self._local() or (origin and origin != f"http://{self.headers.get('Host')}") or self.headers.get("X-Research-Console") != "1":
                return self._json(403, {"ok": False, "message": "Use the local console to control research."})
            if self.path not in ("/api/action", "/api/plots", "/api/checks", "/api/reviews", "/api/lessons", "/api/followups",
                                 "/api/reports"):
                return self._json(404, {"ok": False, "message": "Action endpoint not found."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Invalid request")
                self.connection.settimeout(2)
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Invalid request")
            except (OSError, ValueError, TypeError, KeyError):
                return self._json(400, {"ok": False, "message": "Send a valid JSON request."})
            if self.path == "/api/plots":
                code, result = lab.generate_plot(body.get("id"))
                return self._json(code, result)
            if self.path == "/api/checks":
                code, result = lab.manual_check(body.get("tool"), body.get("args", {}))
                return self._json(code, result)
            if self.path == "/api/reviews":
                code, result = lab.review_check(body.get("check_id"), body.get("focus", ""))
                return self._json(code, result)
            if self.path == "/api/followups":
                code, result = lab.run_followup(body.get("review_id"))
                return self._json(code, result)
            if self.path == "/api/lessons":
                code, result = lab.update_lesson(body)
                return self._json(code, result)
            if self.path == "/api/reports":
                code, result = lab.request_dossier(body) if body.get("kind") == "dossier" else lab.request_report(body)
                return self._json(code, result)
            ok, message = lab.action(body.get("action"))
            return self._json(200 if ok else 409, {"ok": ok, "message": message})

        def log_message(self, format, *args):
            if sys.stderr is not None and self.path != "/api/state":
                super().log_message(format, *args)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="TimeLine: discovering physics beyond the arrow of time")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "state")
    options = parser.parse_args()
    lab = Lab(options.data_dir, notebook=ROOT / "research-memory.md")
    try:
        with build_server(lab, options.port) as server:
            lab.enable_meaning_search()
            lab.start()
            print(f"TimeLine listening at http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        lab.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

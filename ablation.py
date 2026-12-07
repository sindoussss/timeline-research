"""Ablation experiment: which of the lab's checks actually reduce the writer's mistakes?

The lab added its checks one after another while it ran, so its own history cannot say which check helped. This
script replays the writer on the same situations under different pipelines and scores every result the same way.

For each sampled journal context from the lab's history (the exact data a past entry was written from):
  1. The writer drafts one entry. This draft is shared by every configuration, so they differ only in the checks.
  2. Each configuration processes that draft:
       plain        the baseline: the same model and data with an ordinary prompt (no rules, lessons or feedback) and
                    no checks; it writes its own draft, since the lab's prompt is exactly what it leaves out
       raw          the draft as written, no checks
       fix_basic    check and fix (two rounds) without the check of formulas in the text
       fix_full     check and fix with every quick check
       fix_self     fix_full, then the self-check (one revision, kept only if it is no worse)
  3. Every final entry is scored by the same automatic checks (all of them), recording how many mistakes remain and
     of which kind, and the idea's own calculation, formula and derivation verdicts.
  4. With --review, the independent checker model also judges each final entry (agree or disagree).

Results go to ablation.sqlite3 in the data folder, one row per (context, configuration), so a run can stop and resume.
Every prompt and answer is kept. Groq's free tier is shared with the lab, so calls are spaced out (--gap) and the run
waits and resumes after a rate limit.

    python ablation.py --data-dir <data> --contexts 40 [--review] [--gap 20]
    python ablation.py --data-dir <data> --report
"""
import argparse
import json
import random
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import precheck
import research
import selfcheck
import teacher

CONFIGS = ("plain", "raw", "fix_basic", "fix_full", "fix_self")
POST_HOC = ("draft_check", "self_check", "written_by")      # Context keys the lab added after the entry was written.
# What the lab has learned and passes to the writer. The plain baseline gets the same research data without these.
LEARNED = ("lab_memory", "approved_lessons", "reviewer_feedback", "example_check", "surviving_formulas")
BOOTSTRAP = 2000
SEED = 20261129
SMALL_ANSWER = 2500      # Answer allowance for a retry after Groq says a request is too large.


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def classify(problem):
    """A short label for each kind of mistake, for the report."""
    text = problem.lower()
    for label, keys in (("repeat", ("this repeats",)), ("text formula", ("in learned", "in idea_test", "in next_plan",
                                                                           "in open_question")),
                        ("units or symbols", ("units check", "units of", "not an allowed symbol", "use only these")),
                        ("wrong factor", ("wrong size", "number in front")), ("derivation", ("derivation",)),
                        ("input range", ("outside what",)), ("text vs input", ("the idea says", "time-dilation factor")),
                        ("new physics", ("measurement test", "new-physics", "strength k")),
                        ("case verdict", ("nogo_verdict", "loophole")), ("citation", ("cites", "[p")),
                        ("loop-only check", ("ctc_qubit", "pctc_bit"))):
        if any(key in text for key in keys):
            return label
    return "other"


def plain_prompt(context):
    """The baseline: the same model and the same research data, with an ordinary prompt instead of the lab's.

    No rules, no saved lessons, no reviewer feedback, no worked example, and no check afterwards. The calculator names
    are given so that the baseline can name a calculation at all; otherwise it could not be scored on the same terms."""
    from experiments import tool_catalog
    data = {key: value for key, value in context.items() if key not in LEARNED and key not in POST_HOC}
    tools = "; ".join(f"{tool['id']} ({tool['name']})" for tool in tool_catalog())
    text = ("You are a physicist studying whether travel or signalling to the past is possible. Write one entry in a "
            "research journal as a JSON object with the fields of the schema, based on the data below. Propose one "
            "specific, testable idea for the track named in track_this_hour. Set idea_check to the calculator that "
            f"tests it, chosen from: {tools}. Give its main input as idea_value, and the idea's formula and derivation "
            "in plain maths. Keep the other fields short.\n\nData:\n")
    room = research.CLOUD_JOURNAL_PROMPT_BYTES - len(text.encode("utf-8"))
    return text + json.dumps(data, ensure_ascii=False).encode("utf-8")[:room].decode("utf-8", "ignore")


def no_idea(entry):
    return not entry or research.isnone(entry.get("idea", "")) or research.isnone(entry.get("idea_check", ""))


EMPTY_SCORE = 5     # An entry with no idea or calculation has nothing to check, so it would score zero mistakes.


def score_of(mistakes, entry):
    """Mistakes left, with an entry that proposes nothing counted as EMPTY_SCORE, so saying nothing never wins."""
    return max(EMPTY_SCORE, mistakes) if no_idea(entry) else mistakes


def interval(values, rounds=BOOTSTRAP, seed=SEED):
    """95 % bootstrap interval for a mean."""
    if len(values) < 2:
        return None
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(rounds))
    return [round(means[int(0.025 * rounds)], 3), round(means[int(0.975 * rounds) - 1], 3)]


@contextmanager
def without_text_check():
    """fix_basic: the pipeline as it was before formulas in the text were checked."""
    original = precheck.prose_formula_problems
    precheck.prose_formula_problems = lambda entry: []
    try:
        yield
    finally:
        precheck.prose_formula_problems = original


class Experiment:
    def __init__(self, data_dir, gap=20.0, log=print):
        self.data_dir = Path(data_dir)
        self.gap, self.log = gap, log
        self.lab_db = sqlite3.connect(f"file:{self.data_dir / 'lab.sqlite3'}?mode=ro", uri=True, check_same_thread=False)
        self.db = sqlite3.connect(self.data_dir / "ablation.sqlite3", check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS contexts (id INTEGER PRIMARY KEY, source_entry INTEGER NOT NULL UNIQUE,
                track TEXT, context TEXT NOT NULL, draft TEXT, writer TEXT, at TEXT);
            CREATE TABLE IF NOT EXISTS runs (context_id INTEGER NOT NULL, config TEXT NOT NULL, at TEXT NOT NULL,
                entry TEXT NOT NULL, note TEXT, problems TEXT NOT NULL, n_problems INTEGER NOT NULL,
                checks TEXT NOT NULL, calls INTEGER NOT NULL, review TEXT, PRIMARY KEY (context_id, config));
        """)
        # The teacher only needs its keys and a settings table; it never touches the lab's database here.
        memory = sqlite3.connect(":memory:", check_same_thread=False)
        memory.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT)")
        self.teacher = teacher.Teacher(memory, threading.Lock(), self.data_dir)
        self.last_call = 0.0

    def close(self):
        self.db.close()
        self.lab_db.close()

    # ------------------------------------------------------------------ sampling
    def sample(self, count):
        """Pick journal contexts with an idea, spread over tracks, and store them (the same ones on every resume)."""
        have = self.db.execute("SELECT count(*) FROM contexts").fetchone()[0]
        if have >= count:
            return
        rows = self.lab_db.execute("SELECT id, entry, context FROM journal ORDER BY id").fetchall()
        candidates = []
        for entry_id, entry, context in rows:
            entry, context = json.loads(entry), json.loads(context)
            if research.isnone(entry.get("idea", "")) or not context.get("track_this_hour"):
                continue
            candidates.append((entry_id, context))
        random.Random(SEED).shuffle(candidates)
        taken = {row[0] for row in self.db.execute("SELECT source_entry FROM contexts")}
        with self.db:
            for entry_id, context in candidates:
                if have >= count:
                    break
                if entry_id in taken:
                    continue
                clean = {key: value for key, value in context.items() if key not in POST_HOC}
                self.db.execute("INSERT INTO contexts(source_entry, track, context) VALUES (?,?,?)",
                                (entry_id, clean.get("track_this_hour"), json.dumps(clean)))
                have += 1

    def failed_before(self, source_entry):
        """The dead ends the writer would have been held to at that point in the lab's history."""
        items = []
        for entry_id, entry, result in self.lab_db.execute(
                "SELECT id, entry, idea_result FROM journal WHERE id < ? ORDER BY id DESC", (source_entry,)):
            items.append({"id": entry_id, "source": "journal", "entry": json.loads(entry),
                          "idea_result": json.loads(result) if result else None})
        return precheck.failed_ideas(items)

    # ------------------------------------------------------------------ model calls
    def call(self, prompt, schema, name, model=None, max_tokens=4000):
        """One Groq call, spaced by --gap; waits and retries when every key is resting."""
        while True:
            wait = self.gap - (time.time() - self.last_call)
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.time()
            try:
                return self.teacher._call(prompt, schema, name, max_tokens=max_tokens, model=model)[0]
            except teacher.TeacherError as error:
                if "HTTP 413" in str(error) and max_tokens > SMALL_ANSWER:
                    # Groq's free tier counts the answer allowance against a per-request limit; a journal entry is
                    # far shorter than 4,000 tokens, so ask again with less room for the answer.
                    max_tokens = SMALL_ANSWER
                    continue
                if "resting" not in str(error):
                    raise
                pause = max(60.0, getattr(error, "retry_after", 300))
                self.log(f"  Groq is rate-limited; waiting {pause / 60:.0f} min ({str(error)[:80]})")
                time.sleep(pause)

    def write(self, prompt, name):
        return research.parse_journal(research.clip_journal(self.call(prompt, research.CLOUD_JOURNAL_SCHEMA, name)))

    # ------------------------------------------------------------------ pipelines
    def draft(self, context_id):
        row = self.db.execute("SELECT context, draft FROM contexts WHERE id=?", (context_id,)).fetchone()
        context = json.loads(row[0])
        if row[1]:
            return context, json.loads(row[1])
        entry = self.write(research.cloud_journal_prompt(context), "ablation_draft")
        with self.db:
            self.db.execute("UPDATE contexts SET draft=?, writer=?, at=? WHERE id=?",
                            (json.dumps(entry), self.teacher.model, now(), context_id))
        return context, entry

    def run_config(self, config, context, draft, failed):
        """Returns (final entry, note, model calls used)."""
        if config == "plain":
            try:
                return self.write(plain_prompt(context), "ablation_plain"), None, 1
            except ValueError:
                return {}, {"error": "unreadable answer"}, 1
        if config == "raw":
            return draft, None, 0
        calls = [0]

        def rewrite(current, found):
            calls[0] += 1
            try:
                return self.write(precheck.fix_prompt(context, current, found), "ablation_fix")
            except teacher.TeacherError as error:
                raise RuntimeError(str(error)) from None

        if config == "fix_basic":
            with without_text_check():
                entry, note = precheck.check_and_fix(draft, rewrite, context=context, failed=failed)
            return entry, note, calls[0]
        entry, note = precheck.check_and_fix(draft, rewrite, context=context, failed=failed)
        if config == "fix_full":
            return entry, note, calls[0]
        from lab import idea_verdict
        results = selfcheck.preview(entry, idea_verdict)
        if not results:
            return entry, note, calls[0]
        calls[0] += 1
        try:
            revised = self.write(selfcheck.revise_prompt(context, entry, results, precheck.FIX_PROMPT_BYTES),
                                 "ablation_self_check")
        except (teacher.TeacherError, ValueError):
            return entry, note, calls[0]
        if selfcheck.changed_fields(entry, revised) and \
                len(precheck.problems(revised, context, failed)) <= len(precheck.problems(entry, context, failed)):
            return revised, {**(note or {}), "self_check_revised": True}, calls[0]
        return entry, note, calls[0]

    def score(self, entry, context, failed):
        from lab import idea_verdict
        if not entry:
            return ["The writer returned an unreadable entry."], []
        found = precheck.problems(entry, context, failed)
        checks = selfcheck.preview(entry, idea_verdict) if not research.isnone(entry.get("idea", "")) else []
        return found, checks

    def review(self, entry, context, checks):
        item = {"context": context, "entry": entry, "idea_result": checks}
        checker = self.teacher.checker_for(self.teacher.model)
        raw = self.call(teacher.journal_request(item), teacher.JOURNAL_SCHEMA, "ablation_review", model=checker,
                        max_tokens=3000)
        result = teacher.parse_journal(raw)
        return {**result, "model": checker}

    # ------------------------------------------------------------------ the run
    def run(self, contexts, with_review=False):
        self.sample(contexts)
        ids = [row[0] for row in self.db.execute("SELECT id FROM contexts ORDER BY id LIMIT ?", (contexts,))]
        for number, context_id in enumerate(ids, 1):
            done = {row[0] for row in self.db.execute("SELECT config FROM runs WHERE context_id=?", (context_id,))}
            if len(done) == len(CONFIGS) and (not with_review or self._reviewed(context_id)):
                continue
            source = self.db.execute("SELECT source_entry FROM contexts WHERE id=?", (context_id,)).fetchone()[0]
            self.log(f"[{number}/{len(ids)}] context from journal entry #{source}")
            context, draft = self.draft(context_id)
            failed = self.failed_before(source)
            for config in CONFIGS:
                if config not in done:
                    entry, note, calls = self.run_config(config, context, draft, failed)
                    found, checks = self.score(entry, context, failed)
                    with self.db:
                        self.db.execute("INSERT OR REPLACE INTO runs(context_id, config, at, entry, note, problems, "
                                        "n_problems, checks, calls) VALUES (?,?,?,?,?,?,?,?,?)",
                                        (context_id, config, now(), json.dumps(entry), json.dumps(note, default=str),
                                         json.dumps(found), len(found), json.dumps(checks), calls))
                    self.log(f"    {config:10s} {len(found)} mistake(s) left, {calls} extra call(s)")
                if with_review:
                    row = self.db.execute("SELECT entry, checks, review FROM runs WHERE context_id=? AND config=?",
                                          (context_id, config)).fetchone()
                    if not row[2]:
                        verdict = self.review(json.loads(row[0]), context, json.loads(row[1]))
                        with self.db:
                            self.db.execute("UPDATE runs SET review=? WHERE context_id=? AND config=?",
                                            (json.dumps(verdict), context_id, config))
                        self.log(f"    {config:10s} checker: {verdict['verdict']}")

    def _reviewed(self, context_id):
        return self.db.execute("SELECT count(*) FROM runs WHERE context_id=? AND review IS NOT NULL",
                               (context_id,)).fetchone()[0] == len(CONFIGS)

    # ------------------------------------------------------------------ results
    def report(self):
        return report(self.db)


def report(db):
    """Per configuration: contexts scored, mean mistakes left, the score (an entry with no idea counts as EMPTY_SCORE)
    with a 95 % interval, share with no idea, share clean, extra calls, checker agreement, mistakes by kind, and how much
    lower the score is than the plain baseline's. Only contexts scored under every configuration are compared."""
    complete = [row[0] for row in db.execute(
        "SELECT context_id FROM runs GROUP BY context_id HAVING count(*) = ?", (len(CONFIGS),))]
    if not complete:
        return {"contexts": 0, "configs": {}}
    marks = ",".join("?" * len(complete))
    out = {"contexts": len(complete), "configs": {}}
    per_context = {}
    for config in CONFIGS:
        rows = db.execute(f"SELECT problems, n_problems, calls, review, entry, context_id FROM runs "
                          f"WHERE config=? AND context_id IN ({marks})", (config, *complete)).fetchall()
        entries = [json.loads(row[4]) for row in rows]
        kinds = {}
        for row in rows:
            for problem in json.loads(row[0]):
                kinds[classify(problem)] = kinds.get(classify(problem), 0) + 1
        reviews = [json.loads(row[3]) for row in rows if row[3]]
        scores = [score_of(row[1], entry) for row, entry in zip(rows, entries)]
        count = len(rows)
        out["configs"][config] = {
            "mean_mistakes": round(sum(row[1] for row in rows) / count, 3),
            "mean_score": round(sum(scores) / count, 3),
            "ci95": interval(scores),
            "no_idea_share": round(sum(map(no_idea, entries)) / count, 3),
            # Clean means no mistake left and an idea with a calculation; saying nothing is not clean.
            "clean_share": round(sum(row[1] == 0 and not no_idea(entry) for row, entry in zip(rows, entries)) / count, 3),
            "mean_extra_calls": round(sum(row[2] for row in rows) / count, 2),
            "reviewed": len(reviews),
            "checker_agreement": round(sum(r["verdict"] == "agree" for r in reviews) / len(reviews), 3)
            if reviews else None,
            "mistakes_by_kind": dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
        }
        per_context[config] = {row[5]: score for row, score in zip(rows, scores)}
    for config in CONFIGS[1:]:
        diffs = [per_context["plain"][key] - per_context[config][key] for key in complete]
        out["configs"][config]["fewer_than_plain"] = {"mean": round(sum(diffs) / len(diffs), 3), "ci95": interval(diffs)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--contexts", type=int, default=40, help="how many journal contexts to replay")
    parser.add_argument("--review", action="store_true", help="also ask the independent checker about each result")
    parser.add_argument("--gap", type=float, default=20.0, help="seconds between Groq calls")
    parser.add_argument("--report", action="store_true", help="print the results so far and stop")
    args = parser.parse_args()
    experiment = Experiment(args.data_dir, gap=args.gap)
    if not args.report:
        if not experiment.teacher.enabled:
            raise SystemExit("No Groq key: put groq-key.txt in the data folder.")
        experiment.run(args.contexts, with_review=args.review)
    print(json.dumps(experiment.report(), indent=2))
    experiment.close()


if __name__ == "__main__":
    main()

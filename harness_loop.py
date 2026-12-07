"""Harness loop: propose, probe and compose changes to the writer's guidance, and keep only measured improvements.

Adapted from Harness² (Xu et al., arXiv:2610.14224), which improves an agent by editing its harness instead of its
weights and judges candidate edits without a verifier. Here the lab's mechanical checks are the verifier, so an edit is
accepted only when it measurably reduces mistakes on situations it was not made from.

The only thing this loop may change is one short block of writer guidance appended to the journal prompt
(writer-guidance.txt in the data folder). The checks, calculators, verdicts, ladder and code are never touched.

One round:
  1. Probe   the current guidance writes raw drafts on older journal situations (twice each; the writer is random).
  2. Propose a model of a different family from the writer reads the mistakes the checks found and writes two revised
             guidance texts: one on general habits, one on the physics.
  3. Probe   both candidates write on the same situations.
  4. Compose if neither candidate beat the current guidance, keep it; otherwise a model merges what helped.
  5. Test    the current and the composed guidance write on newer, held-out situations. The composed text passes only
             if mistakes fall by more than noise (paired bootstrap, 95 % lower bound above zero), entries without an
             idea or calculation do not become more common, and no kind of mistake rises clearly.
  6. Adopt   only by hand: --adopt ROUND writes the guidance the lab uses; --rollback restores the previous one.

An entry with no idea, no calculation, or (new physics track) no formula scores as EMPTY_SCORE mistakes, so the writer
cannot improve by saying nothing. Results go to harness.sqlite3 in the data folder; a stopped round resumes.

    python harness_loop.py --data-dir <data> [--probe 15] [--heldout 25] [--repeats 2] [--review] [--gap 20]
    python harness_loop.py --data-dir <data> --probe 3 --heldout 3 --repeats 1 --results dry.sqlite3   (dry run)
    python harness_loop.py --data-dir <data> --report
    python harness_loop.py --data-dir <data> --adopt 1
    python harness_loop.py --data-dir <data> --rollback
"""
import argparse
import hashlib
import json
import os
import random
import sqlite3
from pathlib import Path

import ablation
import precheck
import research

PROBE, HELDOUT, REPEATS = 15, 25, 2
EMPTY_SCORE = ablation.EMPTY_SCORE   # An entry that proposes nothing counts as five mistakes.
BOOTSTRAP, SEED = 2000, 20261203
MAX_EXAMPLES = 12
KIND_SLACK = 2            # A kind of mistake "rises clearly" when it grows by more than max(2, half its old count).
AGREEMENT_SLACK = 0.1

PROPOSE_SCHEMA = {"type": "object", "required": ["general", "physics", "reason"], "additionalProperties": False,
                  "properties": {"general": {"type": "string"}, "physics": {"type": "string"},
                                 "reason": {"type": "string"}}}
COMPOSE_SCHEMA = {"type": "object", "required": ["decision", "guidance", "reason"], "additionalProperties": False,
                  "properties": {"decision": {"type": "string", "enum": ["compose", "keep"]},
                                 "guidance": {"type": "string"}, "reason": {"type": "string"}}}

RULES = ("Rules: keep whatever in the current guidance still helps. Never tell the writer to avoid proposing ideas, to "
         "write 'none', or to skip a calculation; an entry without an idea or calculation counts as a failure. Do not "
         "describe how the checks work and do not give answers for particular cases. Plain sentences, no headings, at "
         f"most {research.GUIDANCE_CHARS} characters.")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def is_empty(entry, track):
    if research.isnone(entry.get("idea", "")) or research.isnone(entry.get("idea_check", "")):
        return True
    return track == "new physics" and research.isnone(entry.get("idea_formula", ""))


def bootstrap_lower(diffs, rounds=BOOTSTRAP, seed=SEED):
    """Lower end of the 95 % interval for the mean of the paired differences."""
    rng, n = random.Random(seed), len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)]


def clean(text):
    return " ".join(str(text or "").split())[:research.GUIDANCE_CHARS]


class Loop:
    def __init__(self, data_dir, gap=20.0, log=print, results=None):
        self.data_dir, self.log = Path(data_dir), log
        self.exp = ablation.Experiment(data_dir, gap=gap, log=log)     # Groq calls, rate-limit waits, scoring.
        self.db = sqlite3.connect(results or self.data_dir / "harness.sqlite3", check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS versions (hash TEXT PRIMARY KEY, text TEXT NOT NULL, parent TEXT, at TEXT);
            CREATE TABLE IF NOT EXISTS situations (id INTEGER PRIMARY KEY, source_entry INTEGER NOT NULL UNIQUE,
                split TEXT NOT NULL, track TEXT, context TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS drafts (situation_id INTEGER NOT NULL, version TEXT NOT NULL,
                repeat INTEGER NOT NULL, entry TEXT NOT NULL, problems TEXT NOT NULL, empty INTEGER NOT NULL,
                score REAL NOT NULL, review TEXT, at TEXT, PRIMARY KEY (situation_id, version, repeat));
            CREATE TABLE IF NOT EXISTS rounds (id INTEGER PRIMARY KEY, base TEXT NOT NULL, general TEXT,
                physics TEXT, composed TEXT, decision TEXT, status TEXT NOT NULL, report TEXT, at TEXT);
        """)

    def close(self):
        self.db.close()
        self.exp.close()

    # ------------------------------------------------------------------ versions
    def version(self, text, parent=None):
        text = clean(text)
        key = digest(text)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO versions VALUES (?,?,?,?)", (key, text, parent, ablation.now()))
        return key

    def text(self, key):
        return self.db.execute("SELECT text FROM versions WHERE hash=?", (key,)).fetchone()[0]

    # ------------------------------------------------------------------ situations
    def sample(self, probe, heldout):
        """Held-out situations are the newest eligible journal contexts; probe situations are drawn from older ones."""
        if self.db.execute("SELECT count(*) FROM situations").fetchone()[0]:
            return
        eligible = []
        for entry_id, entry, context in self.exp.lab_db.execute("SELECT id, entry, context FROM journal ORDER BY id"):
            entry, context = json.loads(entry), json.loads(context)
            if not research.isnone(entry.get("idea", "")) and context.get("track_this_hour"):
                eligible.append((entry_id, {k: v for k, v in context.items() if k not in ablation.POST_HOC}))
        if len(eligible) < probe + heldout:
            raise SystemExit(f"Only {len(eligible)} journal entries with an idea; need {probe + heldout}.")
        held, older = eligible[-heldout:], eligible[:-heldout]
        random.Random(SEED).shuffle(older)
        with self.db:
            for split, items in (("probe", older[:probe]), ("heldout", held)):
                for entry_id, context in items:
                    self.db.execute("INSERT INTO situations(source_entry, split, track, context) VALUES (?,?,?,?)",
                                    (entry_id, split, context["track_this_hour"], json.dumps(context)))

    def situations(self, split):
        return [(row[0], row[1], row[2], json.loads(row[3])) for row in self.db.execute(
            "SELECT id, source_entry, track, context FROM situations WHERE split=? ORDER BY id", (split,))]

    # ------------------------------------------------------------------ drafting and scoring
    def draft_all(self, version, split, repeats):
        guidance = self.text(version)
        for situation_id, source, track, context in self.situations(split):
            failed = None
            for repeat in range(repeats):
                if self.db.execute("SELECT 1 FROM drafts WHERE situation_id=? AND version=? AND repeat=?",
                                   (situation_id, version, repeat)).fetchone():
                    continue
                failed = failed if failed is not None else self.exp.failed_before(source)
                try:
                    entry = self.exp.write(research.cloud_journal_prompt(context, guidance), "harness_draft")
                    found = precheck.problems(entry, context, failed)
                except ValueError:
                    entry, found = {}, ["The writer returned an unreadable entry."]
                empty = is_empty(entry, track)
                score = max(EMPTY_SCORE, len(found)) if empty else len(found)   # Same rule as ablation.score_of.
                with self.db:
                    self.db.execute("INSERT INTO drafts(situation_id, version, repeat, entry, problems, empty, score, "
                                    "at) VALUES (?,?,?,?,?,?,?,?)", (situation_id, version, repeat, json.dumps(entry),
                                                                     json.dumps(found), int(empty), score, ablation.now()))
                self.log(f"    {split} #{source} [{version}] {'no idea' if empty else f'{len(found)} mistake(s)'}")

    def rows(self, version, split):
        return self.db.execute("SELECT d.situation_id, d.score, d.empty, d.problems, d.review, d.entry, s.track "
                               "FROM drafts d JOIN situations s ON s.id = d.situation_id "
                               "WHERE d.version=? AND s.split=?", (version, split)).fetchall()

    def summary(self, version, split):
        rows = self.rows(version, split)
        if not rows:
            return None
        kinds = {}
        for row in rows:
            for problem in json.loads(row[3]):
                kinds[ablation.classify(problem)] = kinds.get(ablation.classify(problem), 0) + 1
        reviews = [json.loads(row[4]) for row in rows if row[4]]
        return {"drafts": len(rows), "mean_score": round(sum(r[1] for r in rows) / len(rows), 3),
                "empty_share": round(sum(r[2] for r in rows) / len(rows), 3),
                "mistakes_by_kind": dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
                "checker_agreement": round(sum(r["verdict"] == "agree" for r in reviews) / len(reviews), 3)
                if reviews else None}

    def per_situation(self, version, split):
        totals = {}
        for situation_id, score, *_ in self.rows(version, split):
            totals.setdefault(situation_id, []).append(score)
        return {key: sum(values) / len(values) for key, values in totals.items()}

    # ------------------------------------------------------------------ propose and compose
    def proposer(self):
        return self.exp.teacher.checker_for(self.exp.teacher.model)

    def propose(self, base):
        examples = []
        for _, score, empty, problems, _, entry, track in self.rows(base, "probe"):
            if score and len(examples) < MAX_EXAMPLES:
                idea = json.loads(entry).get("idea", "")
                examples.append({"track": track, "idea": str(idea)[:200],
                                 "mistakes": ["no idea or calculation"] if empty else json.loads(problems)[:3]})
        stats = self.summary(base, "probe")
        prompt = ("You improve the guidance given to a language model that writes journal entries for a physics lab "
                  "studying time travel. The lab checks every entry mechanically: units, numerical factors, derivations, "
                  "repeats of failed ideas, and the text against the calculation. These are the mistakes the checks found "
                  "in drafts written with the current guidance.\n\n"
                  f"Current guidance (may be empty):\n{self.text(base) or '(none)'}\n\n"
                  f"Mean mistakes per entry: {stats['mean_score']}. Mistakes by kind: {json.dumps(stats['mistakes_by_kind'])}\n"
                  f"Examples:\n{json.dumps(examples, ensure_ascii=False, indent=1)}\n\n"
                  "Write two revised versions of the whole guidance. 'general': habits that would have prevented these "
                  "mistakes, such as copying symbol names exactly and checking units before writing a formula. 'physics': "
                  "advice on the physics these mistakes got wrong. 'reason': one sentence on what you changed and why.\n"
                  + RULES)
        answer = json.loads(self.exp.call(prompt, PROPOSE_SCHEMA, "harness_propose", model=self.proposer(),
                                          max_tokens=3000))
        return clean(answer.get("general")), clean(answer.get("physics")), clean(answer.get("reason"))

    def compose(self, base, general, physics):
        versions = {"current": base, "general": general, "physics": physics}
        block = "\n\n".join(f"{name.upper()}:\n{self.text(key) or '(none)'}\nOn the probe situations: "
                            f"{json.dumps(self.summary(key, 'probe'))}" for name, key in versions.items())
        prompt = ("Three versions of the guidance given to a language model that writes physics journal entries, and how "
                  "each did on the same situations (mean_score: mistakes per entry, lower is better; empty_share: entries "
                  "with no idea or calculation, which count as failures).\n\n" + block + "\n\n"
                  "Write the final guidance: keep the advice that lowered mistakes, drop advice that did not help, and "
                  "merge where both candidates helped. Answer decision 'keep' if no candidate did better than the current "
                  "guidance. 'reason': one sentence.\n" + RULES)
        answer = json.loads(self.exp.call(prompt, COMPOSE_SCHEMA, "harness_compose", model=self.proposer(),
                                          max_tokens=3000))
        return answer.get("decision"), clean(answer.get("guidance")), clean(answer.get("reason"))

    # ------------------------------------------------------------------ the decision
    def review_all(self, version):
        for situation_id, source, track, context in self.situations("heldout"):
            row = self.db.execute("SELECT entry, review FROM drafts WHERE situation_id=? AND version=? AND repeat=0",
                                  (situation_id, version)).fetchone()
            if row and not row[1]:
                entry = json.loads(row[0])
                checks = self.exp.score(entry, context, [])[1]
                verdict = self.exp.review(entry, context, checks)
                with self.db:
                    self.db.execute("UPDATE drafts SET review=? WHERE situation_id=? AND version=? AND repeat=0",
                                    (json.dumps(verdict), situation_id, version))

    def decide(self, base, new):
        before, after = self.per_situation(base, "heldout"), self.per_situation(new, "heldout")
        common = sorted(set(before) & set(after))
        diffs = [before[key] - after[key] for key in common]
        lower = bootstrap_lower(diffs) if diffs else 0.0
        old, fresh = self.summary(base, "heldout"), self.summary(new, "heldout")
        reasons = []
        if lower <= 0:
            reasons.append(f"mistakes did not fall by more than noise (95 % lower bound of the drop {lower:+.2f})")
        if fresh["empty_share"] > old["empty_share"]:
            reasons.append(f"more entries without an idea or calculation ({fresh['empty_share']:.0%} vs "
                           f"{old['empty_share']:.0%})")
        for kind, count in fresh["mistakes_by_kind"].items():
            previous = old["mistakes_by_kind"].get(kind, 0)
            if count > previous + max(KIND_SLACK, previous / 2):
                reasons.append(f"more '{kind}' mistakes ({count} vs {previous})")
        if None not in (old["checker_agreement"], fresh["checker_agreement"]) and \
                fresh["checker_agreement"] < old["checker_agreement"] - AGREEMENT_SLACK:
            reasons.append(f"the checker agreed less often ({fresh['checker_agreement']:.0%} vs "
                           f"{old['checker_agreement']:.0%})")
        return {"passed": not reasons, "reasons": reasons, "situations": len(diffs),
                "mean_drop": round(sum(diffs) / len(diffs), 3) if diffs else 0.0, "lower_95": round(lower, 3),
                "current": old, "candidate": fresh}

    # ------------------------------------------------------------------ one round
    def run_round(self, probe=PROBE, heldout=HELDOUT, repeats=REPEATS, review=False):
        self.sample(probe, heldout)
        base = self.version(research.read_guidance(self.data_dir))
        row = self.db.execute("SELECT id, base, general, physics, composed, decision FROM rounds "
                              "WHERE status='running' ORDER BY id DESC LIMIT 1").fetchone()
        if row and row[1] != base:                     # The adopted guidance changed since this round started.
            with self.db:
                self.db.execute("UPDATE rounds SET status='stale' WHERE id=?", (row[0],))
            row = None
        if not row:
            with self.db:
                cursor = self.db.execute("INSERT INTO rounds(base, status, at) VALUES (?, 'running', ?)",
                                         (base, ablation.now()))
            row = (cursor.lastrowid, base, None, None, None, None)
        round_id, _, general, physics, composed, decision = row
        self.log(f"Round {round_id}: probing the current guidance [{base}]")
        self.draft_all(base, "probe", repeats)

        if not general:
            general_text, physics_text, reason = self.propose(base)
            general, physics = self.version(general_text, base), self.version(physics_text, base)
            with self.db:
                self.db.execute("UPDATE rounds SET general=?, physics=? WHERE id=?", (general, physics, round_id))
            self.log(f"  proposed [{general}] and [{physics}]: {reason}")
        for key in (general, physics):
            self.log(f"Round {round_id}: probing candidate [{key}]")
            self.draft_all(key, "probe", repeats)

        if not decision:
            current = self.summary(base, "probe")["mean_score"]
            better = [key for key in (general, physics) if key != base and
                      self.summary(key, "probe")["mean_score"] < current]
            if not better:
                decision, reason = "keep", "neither candidate made fewer mistakes than the current guidance"
            else:
                decision, text, reason = self.compose(base, general, physics)
                composed = self.version(text, base) if decision == "compose" and text else None
                if composed in (None, base):
                    decision = "keep"
            with self.db:
                self.db.execute("UPDATE rounds SET composed=?, decision=? WHERE id=?", (composed, decision, round_id))
            self.log(f"  compose: {decision} ({reason})")
        if decision == "keep":
            report = {"passed": False, "reasons": ["kept the current guidance"],
                      "probe": {key: self.summary(key, "probe") for key in (base, general, physics)}}
            return self._finish(round_id, "kept", report)

        self.log(f"Round {round_id}: held-out test, current [{base}] against composed [{composed}]")
        self.draft_all(base, "heldout", repeats)
        self.draft_all(composed, "heldout", repeats)
        if review:
            self.review_all(base)
            self.review_all(composed)
        report = self.decide(base, composed)
        report["probe"] = {key: self.summary(key, "probe") for key in (base, general, physics)}
        report["composed_text"] = self.text(composed)
        return self._finish(round_id, "passed" if report["passed"] else "failed", report)

    def _finish(self, round_id, status, report):
        with self.db:
            self.db.execute("UPDATE rounds SET status=?, report=? WHERE id=?", (status, json.dumps(report), round_id))
        self.log(f"Round {round_id}: {status}" + ("" if report["passed"] else f" ({'; '.join(report['reasons'])})"))
        return {"round": round_id, "status": status, **report}

    # ------------------------------------------------------------------ adopting by hand
    def _write_guidance(self, text):
        path = self.data_dir / research.GUIDANCE_FILE
        if not text:
            path.unlink(missing_ok=True)
            return
        temporary = path.with_suffix(".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, path)

    def adopt(self, round_id):
        row = self.db.execute("SELECT base, composed, status FROM rounds WHERE id=?", (round_id,)).fetchone()
        if not row or row[2] != "passed":
            raise SystemExit(f"Round {round_id} did not pass its held-out test, so it cannot be adopted.")
        if digest(research.read_guidance(self.data_dir)) != row[0]:
            raise SystemExit("The lab's guidance changed since this round was tested. Run a new round.")
        self._write_guidance(self.text(row[1]))
        with self.db:
            self.db.execute("UPDATE rounds SET status='adopted' WHERE id=?", (round_id,))
        return self.text(row[1])

    def rollback(self):
        current = digest(research.read_guidance(self.data_dir))
        row = self.db.execute("SELECT parent FROM versions WHERE hash=?", (current,)).fetchone()
        if not row or row[0] is None:
            raise SystemExit("There is no earlier guidance to go back to.")
        self._write_guidance(self.text(row[0]))
        return self.text(row[0])

    def report(self):
        return [{"round": row[0], "status": row[1], **(json.loads(row[2]) if row[2] else {})}
                for row in self.db.execute("SELECT id, status, report FROM rounds ORDER BY id")]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--probe", type=int, default=PROBE, help="older situations used to propose and compare edits")
    parser.add_argument("--heldout", type=int, default=HELDOUT, help="newest situations used only for the final test")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="drafts per situation and guidance")
    parser.add_argument("--review", action="store_true", help="also ask the independent checker on held-out drafts")
    parser.add_argument("--gap", type=float, default=20.0, help="seconds between Groq calls")
    parser.add_argument("--report", action="store_true", help="print every round's result and stop")
    parser.add_argument("--adopt", type=int, metavar="ROUND", help="use a round's tested guidance in the lab")
    parser.add_argument("--rollback", action="store_true", help="go back to the previous guidance")
    parser.add_argument("--results", help="results database (default: harness.sqlite3 in the data folder); "
                                          "use a separate file for a dry run, since the situations are fixed per file")
    args = parser.parse_args()
    loop = Loop(args.data_dir, gap=args.gap, results=args.results)
    try:
        if args.adopt is not None:
            print("Adopted guidance:\n" + loop.adopt(args.adopt))
        elif args.rollback:
            print("Restored guidance:\n" + (loop.rollback() or "(none)"))
        elif args.report:
            print(json.dumps(loop.report(), indent=2, ensure_ascii=False))
        else:
            if not loop.exp.teacher.enabled:
                raise SystemExit("No Groq key: put groq-key.txt in the data folder.")
            print(json.dumps(loop.run_round(args.probe, args.heldout, args.repeats, args.review), indent=2,
                             ensure_ascii=False))
    finally:
        loop.close()


if __name__ == "__main__":
    main()

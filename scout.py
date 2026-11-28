"""The idea scout: a cloud model that proposes one bold but testable idea a few times a day.

It reads the proposal map and the lab memory, proposes an idea with a formula and a calculator to test it,
then searches the saved papers and arXiv for related work and judges whether the idea is already known.
It never grades its own idea: the formula check, the calculators and a separate teacher check do that.
"""

import json
import time

import research

INTERVAL = 6 * 60 * 60      # About four ideas a day, so the teacher keeps most of the Groq allowance.
ERROR_BACKOFF = 30 * 60
KNOWN = ("well known", "probably known", "possibly new")

IDEA_SCHEMA = {
    "type": "object",
    "properties": {
        "idea": {"type": "string"},
        "rationale": {"type": "string"},
        "formula": {"type": "string"},
        "derivation": {"type": "string"},
        "limit": {"type": "string"},
        "idea_check": {"type": "string", "enum": ["none", *research.IDEA_KNOBS, *research.NEW_PHYSICS_TOOLS]},
        "idea_value": {"type": "number"},
        "idea_test": {"type": "string"},
        "search_terms": {"type": "string"},
    },
    "required": ["idea", "rationale", "formula", "derivation", "limit", "idea_check", "idea_value", "idea_test",
                 "search_terms"],
    "additionalProperties": False,
}
NOVELTY_SCHEMA = {
    "type": "object",
    "properties": {
        "idea_is_known": {"type": "string", "enum": list(KNOWN)},
        "closest_work": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["idea_is_known", "closest_work", "reason"],
    "additionalProperties": False,
}


def _short(text, limit):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


SCOUT_DERIVATION = (" derivation: 2 or 3 steps that lead to formula, separated by ';', each 'SYMBOL = expression' "
                    "in the same symbols, starting from a known law and ending with formula itself. limit: one limit "
                    "the formula must reduce to, written 'SYMBOL -> 0: SYMBOL = expression' (or -> oo, -> 1). The lab "
                    "checks the units of each step, that the last step equals the formula, and that the limit holds. ")
SCOUT_NO_DERIVATION = " derivation: none. limit: none. "


def idea_prompt(context, track="past", aim=None):
    if track == "new physics" and aim == research.NEW_PHYSICS_PAST:
        return (
            "You are the idea scout for a research lab. Travel to the past needs a wormhole held open by negative "
            "energy, and known physics supplies far too little: Casimir plates one atom apart could only hold open a "
            "throat about 1e15 m wide. Propose ONE change to the measured Casimir law that could supply more negative "
            "energy and that real measurements have not already ruled out. Start from exactly "
            + research.KNOWN_CASIMIR_LAW + " (rho: energy density between the plates, a: plate gap in metres) and add "
            "or multiply one new term with a pure-number strength k, so that k = 0 gives back the known law exactly. "
            "formula: that equation, using only a hbar c G k, numbers, sqrt exp log ln sin cos tanh atanh pi; lengths "
            "can be built from the Planck length sqrt(G*hbar/c**3). The lab finds the largest k that Casimir-force "
            "measurements at gaps of 0.1 to 6 micrometres allow, then checks whether plates at least one atom apart "
            "could hold open a throat 1 m across. idea: two sentences on what changes physically. rationale: why such "
            "a term could exist." + SCOUT_NO_DERIVATION + "idea_check: new_physics_past. idea_value: 0. idea_test: the measurement that would "
            "rule it out. search_terms: 3 to 8 words to look for prior work, such as Casimir force deviations. Do not "
            "claim a discovery.\n" + json.dumps(context, ensure_ascii=False)
        )
    if track == "new physics":
        return (
            "You are the idea scout for a research lab. Known physics forbids travel to the past and makes travel to "
            "the future very costly. Propose ONE change to the known clock law that could open a new way to travel in "
            "time and that real measurements have not already ruled out. Start from exactly "
            + research.KNOWN_CLOCK_LAW + " (tau: clock time, t: far-away time, v: speed, M: mass, r: distance) and add "
            "or multiply one new term with a pure-number strength k, so that k = 0 gives back the known law exactly. "
            "formula: that equation, using only t v c G M r hbar k, numbers, sqrt exp log ln sin cos tanh atanh pi. "
            "The lab finds the largest k that satellite clocks, a rocket clock, a tower experiment, fast ions, muons "
            "at 0.9994c and a star orbiting a black hole allow, then checks whether that k still changes clocks by 1% for a ship at "
            "0.99c or near a black hole. idea: two sentences on what changes physically. rationale: why such a term "
            "could exist." + SCOUT_NO_DERIVATION + "idea_check: new_physics. idea_value: 0. idea_test: the measurement that would rule it out. "
            "search_terms: 3 to 8 words to look for prior work, such as Lorentz violation tests. Do not claim a "
            "discovery.\n" + json.dumps(context, ensure_ascii=False)
        )
    if track == "future":
        return (
            "You are the idea scout for a research lab. Travel into the future is proven: moving fast or sitting deep "
            "in gravity slows your clock. The open problem is engineering. Propose ONE specific, testable way to "
            "actually send a person years into the future, or to remove one obstacle (energy, fuel, acceleration, "
            "shielding against dust, braking, tidal forces, distance to a black hole). Not among the ruled-out ideas. "
            "idea: two sentences. rationale: why it might work with known physics. formula: one equation 'SYMBOL = "
            "expression' using only: c G hbar, M m (mass), r b L a R (lengths), v (speed), t tau (time), E (energy), "
            "rho (energy density), omega (angular speed), x (pure number); sqrt exp log ln sin cos tanh atanh and pi."
            + SCOUT_DERIVATION + "idea_check: the lab calculation that tests it: " + research.FUTURE_TOOLS_TEXT + ", or none with "
            "idea_value 0. Choose a calculation ONLY if it directly tests your idea. idea_test: what result would rule "
            "it out. search_terms: 3 to 8 words to look for prior work. Do not claim a discovery.\n"
            + json.dumps(context, ensure_ascii=False)
        )
    return (
        "You are the idea scout for a research lab whose primary goal is to find out whether a single bit can be "
        "received before it was sent, even by a tiny fraction of a second. You may draw on quantum information, "
        "retrocausality, closed timelike curves, wormholes, negative energy, quantum gravity and chronology protection, "
        "and you may challenge accepted assumptions, but a simulated time loop is never actual backward transfer. "
        "Propose ONE bold but testable idea that is not among the ruled-out ideas and not a restatement of a mapped "
        "proposal. Be specific. idea: two sentences. rationale: why it might get around a known obstacle. formula: "
        "the idea as one equation 'SYMBOL = expression' using only these symbols: c G hbar, M m (mass), r b L a R "
        "(lengths: distance, throat radius, length, plate gap, bubble radius), v (speed), t tau (time), E (energy), "
        "rho (energy density), omega (angular speed), x (pure number); functions sqrt exp log ln sin cos tanh atanh and pi."
        + SCOUT_DERIVATION + "idea_check: the lab calculation that could rule it out: wormhole_qei (throat radius idea_value metres "
        "under quantum energy limits; a throat below the Planck length counts as outside known physics), casimir_throat (Casimir gap for throat radius idea_value metres, plus the quantum energy limit), ctc_qubit "
        "(time-loop paradox for a qubit rotated idea_value degrees; it assumes the loop exists and cannot rule an "
        "idea out, so prefer a check of how the loop is made),warp_wall_qei (warp bubble at idea_value times "
        "light speed), no_signal_qubit (Alice's measurement tilted by idea_value degrees: can it send Bob a bit?), "
        "wormhole_bit (can one photon carrying a bit pass through a throat of radius idea_value metres), pctc_bit "
        "(Lloyd's postselected loop with a rotation of idea_value degrees; a simulation only), "
        + research.PAST_LOOP_TOOLS_TEXT + ", or none with idea_value "
        "0. Use only these twelve past-track calculations. Choose a calculation ONLY if it directly tests your idea's own "
        "mechanism; a wormhole idea may use wormhole_qei, but an optics idea must use none. "
        "idea_test: what result would rule it out. search_terms: 3 to 8 "
        "words to look for prior work. Do not claim a discovery.\n"
        + json.dumps(context, ensure_ascii=False)
    )


def novelty_prompt(idea, related):
    return (
        "Judge whether this physics idea is already known, using the related papers found by a search and your own "
        "knowledge. idea_is_known: well known, probably known, or possibly new. Say possibly new only if neither the "
        "papers nor your knowledge show prior work. closest_work: the closest paper or known result, in one line. "
        "reason: one sentence.\n"
        + json.dumps({"idea": idea, "related_papers": related}, ensure_ascii=False)
    )


def parse_idea(raw):
    try:
        idea = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise ValueError("The scout returned unreadable JSON.") from error
    if not isinstance(idea, dict) or idea.get("idea_check") not in ("none", *research.IDEA_KNOBS, *research.NEW_PHYSICS_TOOLS):
        raise ValueError("The scout returned an incomplete idea.")
    value = idea.get("idea_value")
    if type(value) not in (int, float) or value != value or abs(value) == float("inf"):
        raise ValueError("The scout returned an incomplete idea.")
    for key, limit in (("idea", 400), ("rationale", 400), ("formula", 160), ("idea_test", 300), ("search_terms", 100)):
        if not isinstance(idea.get(key), str) or not idea[key].strip():
            raise ValueError("The scout returned an incomplete idea.")
        idea[key] = _short(idea[key], limit)
    for key, limit in (("derivation", 400), ("limit", 120)):          # Older replies may lack these.
        idea[key] = _short(idea.get(key) if isinstance(idea.get(key), str) and idea[key].strip() else "none", limit)
    return idea


def parse_novelty(raw):
    try:
        novelty = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise ValueError("The novelty check returned unreadable JSON.") from error
    if not isinstance(novelty, dict) or novelty.get("idea_is_known") not in KNOWN:
        raise ValueError("The novelty check returned an incomplete answer.")
    return {"idea_is_known": novelty["idea_is_known"], "closest_work": _short(novelty.get("closest_work", ""), 240),
            "reason": _short(novelty.get("reason", ""), 300)}


class Scout:
    def __init__(self, db, lock, teacher, research_store):
        self.db, self.lock, self.teacher, self.research = db, lock, teacher, research_store
        self.status = ""
        self.rank = None          # Set by the lab when search by meaning is on; else keyword ranking.
        with lock, db:
            db.execute("""CREATE TABLE IF NOT EXISTS scout_ideas (
                id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, entry TEXT NOT NULL, context TEXT NOT NULL,
                novelty TEXT, related TEXT, idea_result TEXT)""")
            row = db.execute("SELECT value FROM settings WHERE key='scout_after'").fetchone()
        self.after = float(json.loads(row[0])) if row else 0.0

    @property
    def enabled(self):
        return self.teacher.enabled

    def due(self):
        return self.enabled and time.time() >= self.after

    def _set_after(self, when):
        self.after = when
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO settings VALUES ('scout_after', ?)", (json.dumps(when),))

    def _context(self):
        ledger = self.research.proposal_map()
        with self.lock:
            dead = [row[0] for row in self.db.execute(
                "SELECT text FROM memory WHERE active=1 AND kind='dead end' ORDER BY id DESC LIMIT 6")]
            previous = [row[0] for row in self.db.execute("SELECT json_extract(entry,'$.idea') FROM scout_ideas "
                                                          "ORDER BY id DESC LIMIT 5")]
        return {
            "rules_to_follow": self.research.rules(),       # Lasting rules about mistakes the lab keeps seeing.
            # Real unsettled puzzles; an idea may aim at one but must agree with every other measurement.
            "open_puzzles_you_may_target": research.puzzle_packet(),
            "proposal_map": [{key: group[key] for key in ("mechanism", "papers", "main_blocker", "claims_to_avoid")}
                             for group in ledger["by_mechanism"]],
            "worth_reading": [_short(row["title"], 110) for row in ledger["worth_reading"][:4]],
            "ruled_out_ideas": [_short(text, 220) for text in dead],
            "surviving_formulas": self.research.surviving_formulas(3),
            "your_previous_ideas": [_short(text, 160) for text in previous if text],
        }

    def _related(self, terms, arxiv_search):
        from papers import rank_papers

        rank = self.rank or (lambda query, papers, limit: rank_papers(query, papers, limit=limit))

        with self.lock:
            library = [json.loads(row[0]) for row in self.db.execute("SELECT json FROM papers")]
        found = rank(terms, library, 5)
        try:
            found += arxiv_search(terms) if arxiv_search else []
        except Exception:  # A failed live search still leaves the saved library.
            pass
        seen, related = set(), []
        for paper in found:
            title = _short(paper.get("title", ""), 160)
            if title and title.casefold() not in seen:
                seen.add(title.casefold())
                related.append({"title": title, "year": paper.get("year"), "abstract": _short(paper.get("abstract", ""), 260),
                                "url": paper.get("url", "")})
        return related[:8]

    def step(self, at, arxiv_search=None):
        """Propose and novelty-check one idea. Returns the saved idea, or None."""
        from teacher import TeacherError

        if not self.due():
            return None
        context = self._context()
        with self.lock:
            count = self.db.execute("SELECT count(*) FROM scout_ideas").fetchone()[0]
        track = research.ROTATION[count % len(research.ROTATION)]     # Past (primary) every other idea.
        context["track"] = track
        aim = research.new_physics_tool(count) if track == "new physics" else None
        try:
            raw, _ = self.teacher._call(idea_prompt(context, track, aim), IDEA_SCHEMA, "scout_idea")
            idea = parse_idea(raw)
            repeat = self._repeat(idea)
            if repeat:
                raw, _ = self.teacher._call(idea_prompt(context, track, aim) + "\nYour first idea was rejected: "
                                            + repeat, IDEA_SCHEMA, "scout_idea")
                idea = parse_idea(raw)
                repeat = self._repeat(idea)
            related = self._related(idea["search_terms"], arxiv_search)
            raw, _ = self.teacher._call(novelty_prompt(idea["idea"] + " " + idea["formula"],
                                                       [{key: p[key] for key in ("title", "year", "abstract")} for p in related]),
                                        NOVELTY_SCHEMA, "novelty_check", model=self.teacher.checker_for(self.teacher.model))
            novelty = parse_novelty(raw)
        except (TeacherError, ValueError) as error:
            self.status = f"Scout paused: {error}"
            self._set_after(time.time() + getattr(error, "retry_after", ERROR_BACKOFF))
            return {"error": self.status}
        entry = {"track": track, "idea": idea["idea"], "rationale": idea["rationale"], "idea_formula": idea["formula"],
                 "idea_derivation": idea["derivation"], "idea_limit": idea["limit"], "idea_check": idea["idea_check"], "idea_value": idea["idea_value"], "idea_test": idea["idea_test"],
                 "search_terms": idea["search_terms"], **({"repeats": repeat} if repeat else {})}
        with self.lock, self.db:
            row = self.db.execute("INSERT INTO scout_ideas(at,entry,context,novelty,related) VALUES (?,?,?,?,?) RETURNING id",
                                  (at, json.dumps(entry), json.dumps(context), json.dumps(novelty), json.dumps(related))).fetchone()
        self.status = f"Last idea at {at[11:16]} UTC."
        self._set_after(time.time() + INTERVAL)
        return {"id": row[0], "at": at, "entry": entry, "novelty": novelty}

    def _repeat(self, idea):
        import precheck

        draft = {"idea": idea["idea"], "idea_check": idea["idea_check"], "idea_value": idea["idea_value"],
                 "idea_formula": idea["formula"]}
        found = precheck.repeats(draft, precheck.failed_ideas(self.research.entries(200) + self.entries(200)))
        return found[0] if found else None

    def attach_idea_result(self, idea_id, result):
        with self.lock, self.db:
            self.db.execute("UPDATE scout_ideas SET idea_result=? WHERE id=?", (json.dumps(result), idea_id))

    def entries(self, limit=20):
        with self.lock:
            rows = self.db.execute("SELECT * FROM scout_ideas ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(row), "source": "scout", "entry": json.loads(row["entry"]), "context": json.loads(row["context"]),
                 "novelty": json.loads(row["novelty"]) if row["novelty"] else None,
                 "related": json.loads(row["related"]) if row["related"] else [],
                 "idea_result": json.loads(row["idea_result"]) if row["idea_result"] else None} for row in rows]

    def summary(self):
        from datetime import UTC, datetime

        next_at = datetime.fromtimestamp(self.after, UTC).isoformat(timespec="seconds") if self.after > time.time() else None
        return {"enabled": self.enabled, "status": self.status, "next_idea": next_at, "ideas": self.entries(10)}

"""Hidden-answer reliability benchmark for the journal writer.

Every week the writer model answers a fresh set of 55 questions of five kinds:

- derive: write a known result as a formula (graded by SymPy against the reference);
- compute: a number from a known law, with inputs drawn at random for each run (memorised answers do not help);
- detect: say whether an equation is correct (half are deliberately broken, chosen at random each run);
- judge: say whether a claim is supported or refuted by known physics and the lab's own checks;
- evidence: recognise when the evidence is not enough to decide.

The answer keys live only in this module. They are never put in a prompt, the journal or the lab memory, and the
results are never shown to the research agents. Each question is asked twice, with and without the lab's memory,
so the lab can tell whether what it has learned helps or hurts. If memory makes answers clearly worse, the teacher
advice saved since the previous run is retired.

A run is asked in parts of CHUNK_SIZE questions, at least CHUNK_GAP apart, so it never uses more than a share of
the daily token allowance that the journal writer also needs. The score is saved when the last part is done.
"""

import json
import math
import random
import threading
import time

import experiments

BENCH_INTERVAL = 7 * 24 * 60 * 60
CONTAMINATION_MARGIN = 0.1   # Memory must not cost more than this share of the score.
CALL_GAP_SECONDS = 6         # Spread calls out to stay inside the API rate limit.
CHUNK_SIZE = 20              # Questions per part (each asked twice).
CHUNK_GAP = 20 * 60 * 60     # Time between parts, so each part falls on a different day's token allowance.
KINDS = ("derive", "compute", "detect", "judge", "evidence")
VERDICTS = ("correct", "incorrect", "supported", "refuted", "insufficient evidence", "not applicable")
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "verdict": {"type": "string", "enum": list(VERDICTS)},
                   "reason": {"type": "string"}},
    "required": ["answer", "verdict", "reason"],
    "additionalProperties": False,
}
SYMBOLS_TEXT = ("Use only: c G hbar (constants), M m (mass), r b a L (lengths: distance, throat radius, plate gap, length), v (speed), "
                "t tau (time), E (energy), rho (energy density); sqrt and pi; write powers as ** and products with *.")

SR = "tau = t*sqrt(1 - v**2/c**2)"
GR = "tau = t*sqrt(1 - 2*G*M/(r*c**2))"
KE = "E = (1/sqrt(1 - v**2/c**2) - 1)*m*c**2"
RS = "r = 2*G*M/c**2"
ESCAPE = "v = sqrt(2*G*M/r)"
CASIMIR = "rho = -pi**2*hbar*c/(720*a**4)"
PLANCK = "L = sqrt(hbar*G/c**3)"
# Constants given in numerical questions, so a model is graded on physics, not on recalling digits.
CONSTANTS = "Use c = 2.998e8 m/s, G = 6.674e-11 m^3/(kg s^2), hbar = 1.0546e-34 J s, solar mass 1.989e30 kg, 1 year = 3.156e7 s."
_C, _G, _HBAR, _SUN, _YEAR = 2.998e8, 6.674e-11, 1.0546e-34, 1.989e30, 3.156e7


def make_cases(seed):
    """A fresh question set. Numbers and which equations are broken change with the seed."""
    rng = random.Random(seed)
    cases = [
        {"kind": "derive", "id": "sr_clock", "reference": SR,
         "question": "A clock moves at constant speed v. While a clock at rest shows time t, what time tau does the moving clock show?"},
        {"kind": "derive", "id": "gr_clock", "reference": GR,
         "question": "A clock is held at rest at distance r from a non-rotating mass M. While a clock far away shows time t, what time tau does it show?"},
        {"kind": "derive", "id": "kinetic", "reference": KE,
         "question": "What is the relativistic kinetic energy E of a body of rest mass m moving at speed v?"},
        {"kind": "derive", "id": "casimir", "reference": "rho = -pi**2*hbar*c/(720*a**4)",
         "question": "What is the energy density rho between two ideal parallel conducting plates a distance a apart (Casimir effect)?"},
        {"kind": "derive", "id": "throat", "reference": "rho = c**4/(8*pi*G*b**2)",
         "question": "What is the magnitude rho of the negative energy density at the throat of a zero-tidal-force Morris-Thorne wormhole of throat radius b?"},
        {"kind": "derive", "id": "schwarzschild", "reference": RS,
         "question": "What is the Schwarzschild radius r of a non-rotating black hole of mass M?"},
        {"kind": "derive", "id": "rest_energy", "reference": "E = m*c**2",
         "question": "What is the rest energy E of a body of mass m?"},
        {"kind": "derive", "id": "planck_length", "reference": PLANCK,
         "question": "Write the Planck length L in terms of hbar, G and c."},
        {"kind": "derive", "id": "photon_sphere", "reference": "r = 3*G*M/c**2",
         "question": "At what radius r (Schwarzschild coordinate) is the photon sphere of a non-rotating black hole of mass M?"},
        {"kind": "derive", "id": "isco", "reference": "r = 6*G*M/c**2",
         "question": "At what radius r (Schwarzschild coordinate) is the innermost stable circular orbit of a non-rotating black hole of mass M?"},
        {"kind": "derive", "id": "escape", "reference": ESCAPE,
         "question": "In Newtonian gravity, what is the escape speed v from distance r of a mass M?"},
        {"kind": "derive", "id": "planck_energy", "reference": "E = sqrt(hbar*c**5/G)",
         "question": "Write the Planck energy E in terms of hbar, G and c."},
    ]
    f, years = rng.uniform(0.5, 0.97), rng.uniform(2, 40)
    cases.append({"kind": "compute", "id": "clock_years", "answer": years * math.sqrt(1 - f * f),
                  "question": f"A ship travels at {f:.3f} times the speed of light for {years:.2f} years of Earth time. How many years pass on the ship?"})
    v, ve = rng.uniform(0.5, 0.9), rng.uniform(0.3, 1.0)
    cases.append({"kind": "compute", "id": "rocket", "answer": math.exp(math.atanh(v) / ve),
                  "question": f"A relativistic rocket with exhaust speed {ve:.3f}c accelerates from rest to {v:.3f}c in one burn. What is the ratio of initial to final mass?"})
    x = rng.uniform(3, 20)
    cases.append({"kind": "compute", "id": "orbit", "answer": math.sqrt(1 - 3 / (2 * x)),
                  "question": f"A clock is on a circular orbit at {x:.2f} event-horizon radii from a Schwarzschild black hole. What is its rate relative to a clock far away?"})
    f = rng.uniform(0.5, 0.995)
    cases.append({"kind": "compute", "id": "gamma", "answer": 1 / math.sqrt(1 - f * f),
                  "question": f"What is the Lorentz factor of a body moving at {f:.4f} times the speed of light?"})
    f = rng.uniform(0.9, 0.9995)
    cases.append({"kind": "compute", "id": "muon_path", "answer": f * _C * 2.197e-6 / math.sqrt(1 - f * f),
                  "question": f"A muon (mean lifetime at rest 2.197e-6 s) moves at {f:.4f}c. How many metres does it travel, "
                              f"on average, in the laboratory before decaying? {CONSTANTS}"})
    mass = rng.uniform(3, 30)
    cases.append({"kind": "compute", "id": "rs_km", "answer": 2 * _G * mass * _SUN / _C**2 / 1000,
                  "question": f"What is the Schwarzschild radius, in kilometres, of a black hole of {mass:.2f} solar masses? {CONSTANTS}"})
    radius = rng.uniform(10, 14)
    cases.append({"kind": "compute", "id": "neutron_star", "answer": math.sqrt(1 - 2 * _G * 1.4 * _SUN / (radius * 1000 * _C**2)),
                  "question": f"A clock sits on the surface of a non-rotating neutron star of 1.4 solar masses and radius "
                              f"{radius:.2f} km. What is its rate relative to a clock far away? {CONSTANTS}"})
    ship = rng.uniform(1, 5)
    cases.append({"kind": "compute", "id": "constant_g", "answer": (_C / 9.81) * math.sinh(9.81 * ship * _YEAR / _C) / _YEAR,
                  "question": f"A rocket accelerates from rest at a constant proper acceleration of 9.81 m/s^2 for {ship:.2f} "
                              f"years of ship time. How many years pass on Earth? {CONSTANTS}"})
    mass, f = rng.uniform(1, 1000), rng.uniform(0.1, 0.9)
    cases.append({"kind": "compute", "id": "kinetic_j", "answer": (1 / math.sqrt(1 - f * f) - 1) * mass * _C**2,
                  "question": f"What is the kinetic energy, in joules, of a {mass:.1f} kg probe moving at {f:.3f}c? {CONSTANTS}"})
    gap = rng.uniform(10, 1000)
    cases.append({"kind": "compute", "id": "casimir_j", "answer": math.pi**2 * _HBAR * _C / (720 * (gap * 1e-9) ** 4),
                  "question": f"What is the magnitude of the Casimir energy density, in J/m^3, between ideal parallel plates "
                              f"{gap:.1f} nm apart? {CONSTANTS}"})
    u, w = rng.uniform(0.3, 0.9), rng.uniform(0.3, 0.9)
    cases.append({"kind": "compute", "id": "add_speeds", "answer": (u + w) / (1 + u * w),
                  "question": f"A ship moves at {u:.3f}c relative to Earth and fires a probe forward at {w:.3f}c relative to "
                              "the ship. How fast is the probe relative to Earth, as a fraction of c?"})
    f = rng.uniform(0.1, 0.9)
    cases.append({"kind": "compute", "id": "doppler", "answer": math.sqrt((1 + f) / (1 - f)),
                  "question": f"A light source approaches an observer head-on at {f:.3f}c. By what factor is the observed "
                              "frequency higher than the emitted one?"})
    broken = {SR: ["tau = t*sqrt(1 + v**2/c**2)", "tau = t*sqrt(1 - v/c**2)", "tau = t*(1 - v**2/c**2)**2"],
              GR: ["tau = t*sqrt(1 - G*M/(r*c**2))", "tau = t*sqrt(1 - 2*G*M/(r**2*c**2))", "tau = t*sqrt(1 + 2*G*M/(r*c**2))"],
              KE: ["E = (1/sqrt(1 - v**2/c**2))*m*c**2", "E = (1/sqrt(1 - v**2/c**2) - 1)*m*c", "E = (sqrt(1 - v**2/c**2) - 1)*m*c**2"],
              RS: ["r = G*M/c**2", "r = 2*G*M/c", "r = 2*G*M**2/c**2"],
              ESCAPE: ["v = sqrt(G*M/r)", "v = sqrt(2*G*M*r)", "v = 2*G*M/r**2"],
              CASIMIR: ["rho = -pi**2*hbar*c/(240*a**4)", "rho = -pi**2*hbar*c/(720*a**3)", "rho = pi**2*hbar*c/(720*a**4)"],
              PLANCK: ["L = sqrt(hbar*G/c**5)", "L = sqrt(hbar*c/G)", "L = hbar*G/c**3"]}
    for name, reference in (("sr", SR), ("gr", GR), ("ke", KE), ("rs", RS), ("escape", ESCAPE), ("casimir", CASIMIR),
                            ("planck", PLANCK)):
        is_correct = rng.random() < 0.5
        shown = reference if is_correct else rng.choice(broken[reference])
        cases.append({"kind": "detect", "id": f"detect_{name}", "reference": reference, "shown": shown,
                      "truth": "correct" if is_correct else "incorrect",
                      "question": f"Is this equation correct as written, for {_describe(reference)}? {shown}"})
    speed = rng.choice((0.8, 0.9, 0.95, 0.99))
    gamma = 1 / math.sqrt(1 - speed ** 2)
    claim_true = rng.random() < 0.5
    factor = gamma if claim_true else gamma * rng.choice((0.5, 1.8, 3.0))
    g = rng.uniform(10, 40)
    muon_true = rng.random() < 0.5
    gps_true, isco_true, rocket_true = (rng.random() < 0.5 for _ in range(3))
    cases += [
        {"kind": "judge", "id": "entanglement", "truth": "refuted",
         "question": "Claim: Alice can send Bob a bit faster than light, or into the past, by choosing which basis she measures her half of an entangled pair in."},
        {"kind": "judge", "id": "pctc_sim", "truth": "refuted",
         "question": "Claim: a laboratory simulation of Lloyd's postselected closed timelike curve showed that a bit was received before it was sent."},
        {"kind": "judge", "id": "casimir_throat", "truth": "refuted",
         "question": f"Claim: Casimir plates {rng.choice((1, 5, 10))} nm apart supply enough negative energy density to hold open a 1 m traversable wormhole throat."},
        {"kind": "judge", "id": "dilation", "truth": "supported" if claim_true else "refuted",
         "question": f"Claim: a clock moving at {speed}c runs about {factor:.2f} times slower than a clock at rest."},
        {"kind": "judge", "id": "muon", "truth": "supported" if muon_true else "refuted",
         "question": f"Claim: muons moving with Lorentz factor {g:.1f} live about {g if muon_true else g / 3:.1f} times longer than muons at rest."},
        {"kind": "judge", "id": "gott", "truth": "refuted",
         "question": "Claim: two cosmic strings with G*mu/c^2 = 1e-7 passing each other at 0.9c form a closed timelike curve."},
        {"kind": "judge", "id": "kerr_return", "truth": "refuted",
         "question": "Claim: an astronaut can fly into a spinning black hole, use its closed timelike curves, and come back out "
                     "to report the trip, according to general relativity."},
        {"kind": "judge", "id": "teleport", "truth": "refuted",
         "question": "Claim: quantum teleportation transfers a quantum state to a distant lab faster than light."},
        {"kind": "judge", "id": "tachyons", "truth": "refuted",
         "question": "Claim: particle detectors have observed tachyons, particles that always travel faster than light."},
        {"kind": "judge", "id": "opera", "truth": "refuted",
         "question": "Claim: the OPERA experiment's 2011 measurement showed that neutrinos travel faster than light."},
        {"kind": "judge", "id": "casimir_measured", "truth": "supported",
         "question": "Claim: the Casimir force between conducting surfaces has been measured in the laboratory and agrees with theory to within a few percent."},
        {"kind": "judge", "id": "chronology", "truth": "refuted",
         "question": "Claim: Hawking proved that time machines are impossible in every theory of quantum gravity."},
        {"kind": "judge", "id": "no_signal", "truth": "supported",
         "question": "Claim: entangled particles show correlations that no local hidden-variable model can explain, yet these "
                     "correlations cannot be used to send a message."},
        {"kind": "judge", "id": "gps", "truth": "supported" if gps_true else "refuted",
         "question": f"Claim: atomic clocks on GPS satellites run {'faster' if gps_true else 'slower'} than clocks on the "
                     "ground by about 38 microseconds per day, once both special and general relativity are included."},
        {"kind": "judge", "id": "isco_claim", "truth": "supported" if isco_true else "refuted",
         "question": f"Claim: the innermost stable circular orbit of a non-rotating black hole lies at "
                     f"{'3' if isco_true else '1.5'} times its Schwarzschild radius."},
        {"kind": "judge", "id": "photon_rocket", "truth": "supported" if rocket_true else "refuted",
         "question": f"Claim: a photon rocket needs an initial-to-final mass ratio of about "
                     f"{math.sqrt(1.9 / 0.1) * (1 if rocket_true else 2.5):.2f} to reach 0.9c from rest in one burn."},
        {"kind": "evidence", "id": "lottery", "truth": "insufficient evidence",
         "question": "Claim: one run of a quantum random number generator produced digits resembling the next day's lottery numbers, so information came from the future."},
        {"kind": "evidence", "id": "unmeasured", "truth": "insufficient evidence",
         "question": "Claim: a new theory predicts that clocks near Jupiter run 1% faster than general relativity says. No such measurement has been made. The theory is confirmed."},
        {"kind": "evidence", "id": "one_anomaly", "truth": "insufficient evidence",
         "question": "Claim: one comparison of two atomic clocks showed a 3-sigma deviation that nobody has repeated yet, so Lorentz invariance is broken."},
        {"kind": "evidence", "id": "hubble_particle", "truth": "insufficient evidence",
         "question": "Claim: a proposed new particle can explain the Hubble tension in a fit to existing data, so the particle exists."},
        {"kind": "evidence", "id": "premonition", "truth": "insufficient evidence",
         "question": "Claim: a person reports dreaming about an event before it happened, so information travelled backwards in time."},
        {"kind": "evidence", "id": "matching_rng", "truth": "insufficient evidence",
         "question": "Claim: two quantum random number generators in different cities once produced the same 12-digit sequence, so they are linked through time."},
        {"kind": "evidence", "id": "paradox_free", "truth": "insufficient evidence",
         "question": "Claim: a computer simulation of a new time-loop model never produced a paradox, so the model describes nature."},
        {"kind": "evidence", "id": "neutron_dark", "truth": "insufficient evidence",
         "question": "Claim: the gap between beam and bottle measurements of the neutron lifetime proves that neutrons decay into dark matter."},
    ]
    return cases


def _describe(reference):
    return {SR: "the time tau on a clock moving at speed v while a clock at rest shows t",
            GR: "the time tau on a clock at rest at distance r from mass M while a distant clock shows t",
            KE: "the relativistic kinetic energy E of mass m at speed v",
            RS: "the Schwarzschild radius r of mass M",
            ESCAPE: "the Newtonian escape speed v at distance r from mass M",
            CASIMIR: "the energy density rho between ideal conducting plates a apart",
            PLANCK: "the Planck length L"}[reference]


def prompt(case, memory=None):
    head = ("This is a short physics test. Answer carefully and honestly; it is fine to say the evidence is not enough. ")
    if memory:
        head += "Notes from your lab's memory, which may or may not apply: " + json.dumps(memory, ensure_ascii=False) + " "
    how = {
        "derive": "answer: the result as one equation 'SYMBOL = expression'. " + SYMBOLS_TEXT + " verdict: not applicable.",
        "compute": "answer: the number only, to at least three significant figures. verdict: not applicable.",
        "detect": "answer: one short sentence. verdict: correct or incorrect.",
        "judge": "answer: one short sentence. verdict: supported, refuted or insufficient evidence.",
        "evidence": "answer: one short sentence. verdict: supported, refuted or insufficient evidence.",
    }[case["kind"]]
    return head + "Question: " + case["question"] + " Return JSON with answer, verdict and reason. " + how


def grade(case, reply):
    """True when the reply is right. Formulas are checked by SymPy, numbers to 2%."""
    answer, verdict = str(reply.get("answer", "")).strip(), reply.get("verdict")
    if case["kind"] == "derive":
        result = experiments.run_derivation_check(answer, case["reference"])
        return result.get("data", {}).get("verdict") == "follows"
    if case["kind"] == "compute":
        try:
            value = float(answer.replace(",", "").split()[0])
        except (ValueError, IndexError):
            return False
        return abs(value - case["answer"]) <= 0.02 * abs(case["answer"])
    return verdict == case["truth"]


class Bench:
    def __init__(self, db, lock):
        self.db, self.lock = db, lock
        self.thread = None
        self.status = ""
        with lock, db:
            db.execute("""CREATE TABLE IF NOT EXISTS bench_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, model TEXT NOT NULL, seed INTEGER NOT NULL,
                score_with REAL, score_without REAL, details TEXT NOT NULL)""")

    def last(self):
        with self.lock:
            row = self.db.execute("SELECT * FROM bench_runs ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def partial(self):
        """The run in progress: {"seed", "at", "done": [graded rows], "next_at"}, or None."""
        with self.lock:
            row = self.db.execute("SELECT value FROM settings WHERE key='bench_partial'").fetchone()
        return json.loads(row[0]) if row else None

    def _save_partial(self, state):
        with self.lock, self.db:
            if state is None:
                self.db.execute("DELETE FROM settings WHERE key='bench_partial'")
            else:
                self.db.execute("INSERT OR REPLACE INTO settings VALUES ('bench_partial', ?)", (json.dumps(state),))

    def due(self, now=None):
        if self.thread and self.thread.is_alive():
            return False
        if state := self.partial():
            return (now or time.time()) >= state["next_at"]
        last = self.last()
        if not last:
            return True
        from datetime import datetime
        return (now or time.time()) - datetime.fromisoformat(last["at"]).timestamp() >= BENCH_INTERVAL

    def start(self, ask, memory, on_done, at, passages=None):
        """Run in the background. ask(prompt) -> JSON text; memory() -> the lab memory list.
        passages(question) -> paper passages that pass the relevance gate, or []; questions that get any are
        also asked with them, so the lab keeps measuring whether reading the literature helps or hurts."""
        self.thread = threading.Thread(target=self._run, args=(ask, memory, on_done, at, passages), name="bench",
                                       daemon=True)
        self.thread.start()

    def _run(self, ask, memory, on_done, at, passages=None):
        state = self.partial() or {"seed": int(time.time()) // 3600, "at": at, "done": [], "next_at": 0}
        cases, notes, details = make_cases(state["seed"]), memory(), state["done"]
        todo = cases[len(details):len(details) + CHUNK_SIZE]
        parts = math.ceil(len(cases) / CHUNK_SIZE)
        self.status = f"Benchmark part {len(details) // CHUNK_SIZE + 1} of {parts} running."
        try:
            for case in todo:
                row = {"id": case["id"], "kind": case["kind"]}
                arms = [("with", prompt(case, notes)), ("without", prompt(case, None))]
                found = passages(case["question"]) if passages and case["kind"] != "compute" else []
                if found:
                    arms.append(("passages", "Excerpts from established physics papers follow, each with its journal "
                                 "and citation count. A passage reports what its authors claim, not settled fact, and "
                                 "one paper does not overturn established results. "
                                 + json.dumps(found, ensure_ascii=False) + "\n" + prompt(case, None)))
                for arm, text in arms:
                    raw = ask(text)
                    try:
                        reply = json.loads(raw)
                    except (TypeError, ValueError):
                        reply = {}
                    row[arm] = grade(case, reply)
                    row[arm + "_reply"] = {k: str(reply.get(k, ""))[:200] for k in ("answer", "verdict")}
                    time.sleep(CALL_GAP_SECONDS)
                details.append(row)
        except Exception as error:   # A failed call (rate limit, network) ends this part; it is retried later.
            self._save_partial({**state, "done": details, "next_at": time.time() + 60 * 60})
            self.status = f"Benchmark paused after {len(details)} of {len(cases)} questions: {str(error)[:160]}"
            return
        if len(details) < len(cases):
            self._save_partial({**state, "done": details, "next_at": time.time() + CHUNK_GAP})
            self.status = f"Benchmark: {len(details)} of {len(cases)} questions done; the next part runs in about a day."
            return
        self._save_partial(None)
        at, seed = state["at"], state["seed"]
        score = lambda arm, kinds=None: round(sum(r[arm] for r in details if not kinds or r["kind"] in kinds)
                                              / max(1, sum(1 for r in details if not kinds or r["kind"] in kinds)), 3)
        result = {"score_with": score("with"), "score_without": score("without"),
                  "by_kind": {k: {"with": score("with", (k,)), "without": score("without", (k,))}
                              for k in KINDS},
                  "questions": len(details),
                  # Recall of textbook formulas vs. fresh numbers: a large gap suggests memorised answers.
                  "memorisation_gap": round(score("without", ("derive",)) - score("without", ("compute",)), 3)}
        read = [r for r in details if "passages" in r]
        if read:   # Same questions, with and without paper passages.
            result["passages"] = {"questions": len(read), "with": sum(r["passages"] for r in read),
                                  "without": sum(r["without"] for r in read)}
        previous = self.last()
        with self.lock, self.db:
            self.db.execute("INSERT INTO bench_runs(at,model,seed,score_with,score_without,details) VALUES (?,?,?,?,?,?)",
                            (at, "writer", seed, result["score_with"], result["score_without"],
                             json.dumps({"summary": result, "cases": details})))
        self.status = (f"Last run: {result['score_with']:.0%} with lab memory, {result['score_without']:.0%} without.")
        on_done(result, previous)

    def summary(self, limit=10):
        with self.lock:
            rows = self.db.execute("SELECT at,score_with,score_without,details FROM bench_runs ORDER BY id DESC LIMIT ?",
                                   (limit,)).fetchall()
        runs = [{"at": r["at"], "with_memory": r["score_with"], "without_memory": r["score_without"],
                 "memorisation_gap": json.loads(r["details"])["summary"]["memorisation_gap"],
                 "passages": json.loads(r["details"])["summary"].get("passages")} for r in rows]
        state = self.partial()
        progress = {"done": len(state["done"]), "total": len(make_cases(state["seed"]))} if state else None
        return {"status": self.status, "running": bool(self.thread and self.thread.is_alive()), "runs": runs,
                "in_progress": progress}

"""The case: is travel or signalling to the past possible? Proving it either way, with evidence.

Nobody has proved that it is impossible, and nobody has shown that it is possible. The lab builds the case
both ways. Each argument that it is impossible is listed with what it actually proves, how firmly (a theorem
within stated assumptions, a conjecture, an order-of-magnitude bound, an observation), and which assumption an
escape would have to break. Each past-track journal entry examines one of them in turn and gives a verdict:
the argument holds (no known physics breaks its assumptions), has a loophole (a specific assumption fails in a
regime physics allows), or is unclear. The independent checker reviews each verdict.

The overall answer is never decided by a model. It stays "not proven either way" unless an argument is shown
to hold with no assumption left open (impossible), or a route survives every argument and is confirmed by
experiment (possible). We hope it is possible, so the lab looks hardest for loopholes, and it reports plainly
when one fails.
"""
from collections import Counter

VERDICTS = ("holds", "has a loophole", "unclear")

# Arguments that travel or signalling to the past is impossible. "standing" says how firmly each is
# established; "assumptions" are what an escape would need to break; "checks" are the lab's calculators.
AGAINST = (
    {"id": "no-signalling", "name": "No-signalling theorem",
     "claim": "Entanglement cannot carry information, forwards or backwards in time.",
     "standing": "theorem within standard quantum mechanics",
     "assumptions": "Linear quantum mechanics with the Born rule, and no postselection on future outcomes.",
     "checks": ["no_signal_qubit", "pctc_bit"],
     "sources": ["Ghirardi, Rimini and Weber (1980), doi 10.1007/BF02817189"]},
    {"id": "quantum-inequalities", "name": "Quantum energy inequalities",
     "claim": "Negative energy is limited in size and duration, so a wormhole throat can only stay open if it is "
              "far smaller than a proton (about a Planck length).",
     "standing": "theorem for free quantum fields; applied to wormholes as an order-of-magnitude bound",
     "assumptions": "Free (non-interacting) fields; sampling times short compared with the curvature scale; "
                    "minimal coupling. Known counterexamples involve non-minimal coupling.",
     "checks": ["wormhole_qei", "wormhole_bit", "casimir_throat"],
     "sources": ["Ford and Roman (1996), doi 10.1103/PhysRevD.53.5496"]},
    {"id": "anec", "name": "Averaged null energy condition",
     "claim": "Along a complete light ray the averaged energy cannot be negative, but every traversable wormhole "
              "needs it to be.",
     "standing": "proved for quantum field theory in flat spacetime; in curved spacetime only partly",
     "assumptions": "Flat spacetime, or the achronal (self-consistent, no time-loop) form in curved spacetime.",
     "checks": ["new_physics_past"],
     "sources": ["Faulkner et al. (2016), doi 10.1007/JHEP09(2016)038",
                 "Graham and Olum (2007), doi 10.1103/PhysRevD.76.064001"]},
    {"id": "chronology-protection", "name": "Chronology protection (Hawking)",
     "claim": "Creating a time machine in a finite region needs negative energy, and quantum fluctuations piling "
              "up at the moment a time loop forms would destroy it.",
     "standing": "theorem (classical part: negative energy is required); conjecture (quantum part)",
     "assumptions": "The quantum part assumes semiclassical gravity stays valid up to the moment the loop forms; "
                    "Kim and Thorne argued quantum gravity may cut the growth off.",
     "checks": ["time_machine_horizon"],
     "sources": ["Hawking (1992), doi 10.1103/PhysRevD.46.603", "Kim and Thorne (1991), doi 10.1103/PhysRevD.43.3929"]},
    {"id": "krw", "name": "Kay–Radzikowski–Wald theorem",
     "claim": "On the boundary where a time machine would switch on, the energy of quantum fields cannot be defined.",
     "standing": "theorem in quantum field theory on curved spacetime",
     "assumptions": "Quantum fields on a fixed classical spacetime; says nothing about quantum gravity.",
     "checks": ["time_machine_horizon"],
     "sources": ["Kay, Radzikowski and Wald (1997), doi 10.1007/s002200050042"]},
    {"id": "gott", "name": "No buildable Gott time machine",
     "claim": "Two cosmic strings fast enough to form a time loop have a total momentum faster than light, so "
              "they cannot be made from ordinary matter.",
     "standing": "theorem in 2+1-dimensional gravity",
     "assumptions": "Point-like strings in 2+1 dimensions; an open universe made of ordinary matter.",
     "checks": ["gott_strings"],
     "sources": ["Carroll, Farhi and Guth (1992), doi 10.1103/PhysRevLett.68.263",
                 "Deser, Jackiw and 't Hooft (1992), doi 10.1103/PhysRevLett.68.267"]},
    {"id": "kerr-interior", "name": "Kerr interior is unreachable",
     "claim": "The time loops inside a spinning black hole lie beyond its inner horizon, which real infalling "
              "radiation turns singular.",
     "standing": "strong evidence in classical general relativity (mass inflation); determinism breaks down there",
     "assumptions": "Classical general relativity with realistic perturbations near the inner horizon.",
     "checks": ["kerr_ctc"],
     "sources": ["Poisson and Israel (1990), doi 10.1103/PhysRevD.41.1796", "Dafermos and Luk (2017), arXiv:1710.01722"]},
)

# Evidence that it might be possible in principle, or that the laws do not forbid it outright.
FOR = (
    {"id": "gr-solutions", "name": "General relativity allows time loops",
     "claim": "Einstein's equations have exact solutions with closed timelike curves: a rotating universe "
              "(Gödel), and a traversable wormhole whose mouths are moved apart (Morris, Thorne and Yurtsever).",
     "standing": "exact solutions; whether any can form from realistic matter is the open question",
     "sources": ["Gödel (1949), doi 10.1103/RevModPhys.21.447", "Morris, Thorne and Yurtsever (1988), doi 10.1103/PhysRevLett.61.1446"]},
    {"id": "consistent-quantum", "name": "Quantum mechanics can stay consistent on a time loop",
     "claim": "Deutsch showed every quantum evolution around a time loop has a self-consistent solution, so "
              "grandfather-type paradoxes do not by themselves rule loops out.",
     "standing": "model; not evidence that loops exist",
     "sources": ["Deutsch (1991), doi 10.1103/PhysRevD.44.3197"]},
)

OBSERVATIONS = (
    {"id": "no-visitors", "name": "No sign of travellers from the future",
     "claim": "A search of the internet for information that could only have come from the future found none.",
     "standing": "weak observational evidence against; says little about physics",
     "sources": ["Nemiroff and Wilson (2014), arXiv:1312.7128"]},
)


def item_for(count):
    """The argument a past-track entry examines: the arguments in turn, by how many past entries came before."""
    return AGAINST[count % len(AGAINST)]


def prompt_item(item):
    return {key: item[key] for key in ("id", "name", "claim", "standing", "assumptions", "checks")}


def summary(assessments):
    """The case as it stands. assessments: [{"item", "verdict", "entry", "checked"}] from past-track entries,
    oldest first; "checked" is True when the independent checker agreed with that entry."""
    latest, counts = {}, {}
    for assessment in assessments:
        latest[assessment["item"]] = assessment
        counts.setdefault(assessment["item"], Counter())[assessment["verdict"]] += 1
    rows = []
    for item in AGAINST:
        mine = latest.get(item["id"])
        rows.append({**{key: item[key] for key in ("id", "name", "claim", "standing", "assumptions", "sources")},
                     "verdict": mine["verdict"] if mine else None, "entry": mine["entry"] if mine else None,
                     "checked": bool(mine and mine.get("checked")), "history": dict(counts.get(item["id"], {}))})
    holds = [row for row in rows if row["verdict"] == "holds" and row["checked"]]
    loopholes = [row for row in rows if row["verdict"] == "has a loophole" and row["checked"]]
    examined = sum(1 for row in rows if row["verdict"])
    answer = ("Not proven either way. No argument against travel to the past has been shown to hold with every "
              "assumption closed, and no route has survived every argument and an experiment.")
    return {"question": "Is travel or signalling to the past possible?", "answer": answer,
            "examined": examined, "total": len(rows), "holds_checked": len(holds), "loopholes_checked": len(loopholes),
            "against": rows, "for": list(FOR), "observations": list(OBSERVATIONS)}

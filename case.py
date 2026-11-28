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
     "assumptions": "Linear quantum mechanics with the Born rule, no postselection on future outcomes, and independent "
                    "local subsystems whose observables commute at spacelike separation. Breaking linearity "
                    "(Weinberg-type) or the Born rule allows signalling (Gisin; Polchinski); both are bounded by "
                    "experiment (nonlinear_qm, born_rule). Delayed-choice erasers and postselected loops show "
                    "correlations only after a classical record travels forward in time.",
     "checks": ["no_signal_qubit", "pctc_bit"],
     "sources": ["Ghirardi, Rimini and Weber (1980), doi 10.1007/BF02817189",
                 "Gisin (1990), doi 10.1016/0375-9601(90)90786-N", "Polchinski (1991), doi 10.1103/PhysRevLett.66.397",
                 "Kim et al. (2000), doi 10.1103/PhysRevLett.84.1", "Hensen et al. (2015), doi 10.1038/nature15759"]},
    {"id": "quantum-inequalities", "name": "Quantum energy inequalities",
     "claim": "Negative energy is limited in size and duration, so a wormhole throat can only stay open if it is "
              "far smaller than a proton: below about 1e-31 m, a few thousand Planck lengths, for short sampling.",
     "standing": "theorem for free quantum fields; applied to wormholes as an order-of-magnitude bound",
     "assumptions": "Free (non-interacting) fields; sampling times short compared with the curvature scale; "
                    "minimal coupling. Known counterexamples involve non-minimal coupling.",
     "checks": ["wormhole_qei", "wormhole_bit", "casimir_throat"],
     "sources": ["Ford and Roman (1996), doi 10.1103/PhysRevD.53.5496"]},
    {"id": "anec", "name": "Averaged null energy condition",
     "claim": "Along a complete light ray the averaged energy cannot be negative, but every traversable wormhole "
              "needs it to be.",
     "standing": "proved in flat spacetime, even for interacting fields; in curved spacetime only the achronal form, "
                 "under stated assumptions, and with a known counterexample for conformal coupling",
     "assumptions": "Flat spacetime; or, in curved spacetime, a light ray that is achronal (no two of its points can be "
                    "joined by a slower-than-light path), a globally hyperbolic spacetime, Hadamard states and "
                    "semiclassical gravity. Achronal ANEC leaves open a tunnel joining two mouths in the same "
                    "exterior, where the ray through the tunnel is not achronal.",
     "checks": ["new_physics_past"],
     "sources": ["Faulkner et al. (2016), doi 10.1007/JHEP09(2016)038",
                 "Graham and Olum (2007), doi 10.1103/PhysRevD.76.064001",
                 "Wald and Yurtsever (1991), doi 10.1103/PhysRevD.44.403",
                 "Urban and Olum (2010), doi 10.1103/PhysRevD.81.024039",
                 "Wall (2010), doi 10.1103/PhysRevD.81.024038"]},
    {"id": "chronology-protection", "name": "Chronology protection (Hawking)",
     "claim": "Creating a time machine in a finite region needs negative energy, and quantum fluctuations piling "
              "up at the moment a time loop forms would destroy it.",
     "standing": "theorem (classical part: negative energy is required); conjecture (quantum part)",
     "assumptions": "The quantum part assumes semiclassical gravity stays valid up to the moment the loop forms, that "
                    "vacuum energy gravitates, that the field is in a Hadamard state, and that quantum gravity cuts the "
                    "divergence off at an invariant Planck interval (Hawking) rather than at a Planck time in the "
                    "wormhole's frame (Kim and Thorne, who found a metric distortion of only about (l_P/D)(l_P/c*dt), "
                    "1e-35 for a 1 m wormhole). The vacuum energy diverges as 1/dt**3 with no general cancellation "
                    "between fields (Klinkhammer). Visser showed metric fluctuations hide the onset behind a "
                    "reliability horizon, where semiclassical gravity stops being trustworthy. A special vacuum with "
                    "zero stress tensor exists in Misner space (Li and Gott).",
     "checks": ["time_machine_horizon"],
     "sources": ["Hawking (1992), doi 10.1103/PhysRevD.46.603", "Kim and Thorne (1991), doi 10.1103/PhysRevD.43.3929",
                 "Klinkhammer (1992), doi 10.1103/PhysRevD.46.3388", "Visser (1997), doi 10.1016/S0370-2693(97)01226-4",
                 "Li and Gott (1998), doi 10.1103/PhysRevLett.80.2980"]},
    {"id": "krw", "name": "Kay–Radzikowski–Wald theorem",
     "claim": "On the boundary where a time machine would switch on, the energy of quantum fields cannot be defined.",
     "standing": "theorem in quantum field theory on curved spacetime",
     "assumptions": "A free (linear) field on a fixed, smooth classical spacetime with no back-reaction; a "
                    "compactly generated Cauchy horizon, so the time machine is built in a finite region; a state "
                    "that is Hadamard where physics is still deterministic. Under these, no state stays Hadamard at "
                    "the horizon's base points, where the horizon's light rays pile up, so the energy of the field "
                    "cannot be defined there. It shows that fixed-background quantum field theory fails at a time "
                    "machine, not what quantum gravity does; horizons that are not compactly generated are outside it.",
     "checks": ["time_machine_horizon"],
     "sources": ["Kay, Radzikowski and Wald (1997), doi 10.1007/s002200050042",
                 "Kay (1992), doi 10.1142/S0129055X92000194", "Radzikowski (1996), doi 10.1007/BF02100096",
                 "Krasnikov (1996), doi 10.1103/PhysRevD.54.7322",
                 "Cramer and Kay (1998, two-dimensional Misner space), doi 10.1103/PhysRevD.57.1052"]},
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
     "assumptions": "Classical general relativity; a subextremal black hole whose exterior settles to Kerr at an "
                    "inverse-polynomial rate (Price's law, which assumes no cosmological constant); vacuum or simple "
                    "matter. Under these, the metric stays continuous across part of the Cauchy horizon (Dafermos and "
                    "Luk) but its derivatives are expected to blow up along a weak null singularity, so evolution "
                    "cannot be continued into the time-loop region. With a cosmological constant the decay is "
                    "exponential and strong cosmic censorship is debated (Cardoso et al.); quantum fields diverge at "
                    "the Cauchy horizon even there (Hollands, Wald and Zahn).",
     "checks": ["kerr_ctc"],
     "sources": ["Poisson and Israel (1990), doi 10.1103/PhysRevD.41.1796",
                 "Dafermos and Luk (2025), doi 10.4007/annals.2025.202.2.1",
                 "Carter (1968), doi 10.1103/PhysRev.174.1559", "Ori (1992), doi 10.1103/PhysRevLett.68.2117",
                 "Cardoso et al. (2018), doi 10.1103/PhysRevLett.120.031103",
                 "Hollands, Wald and Zahn (2020), doi 10.1088/1361-6382/ab8052"]},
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


# A loophole is a claim that one assumption fails. Where experiments constrain that assumption, the lab tests
# the loophole against them; where nothing can be measured today, the case says so instead of counting it.
LOOPHOLE_TESTS = {
    "no-signalling": ("nonlinear_qm", "born_rule"),
    "quantum-inequalities": ("new_physics_past",),
    "gott": ("gott_strings",),
}
UNTESTABLE_BECAUSE = {
    "anec": "no finite experiment measures the energy along an entire infinite light ray; Casimir experiments measure "
            "a force between plates, not that integral",
    "chronology-protection": "whether quantum gravity stops the growth of vacuum energy cannot be measured today",
    "krw": "the theorem holds on any fixed classical spacetime; escaping it needs quantum gravity, which no experiment reaches",
    "kerr-interior": "no observation reaches the inner horizon of a black hole",
}
BOUND_VERDICTS = {"ruled out": "closed by measurement", "bounded": "open only below a measured bound",
                  "passes": "survives the measurements"}


def loophole_status(assessment):
    """What the measurements say about a claimed loophole, or None when no loophole was claimed."""
    if assessment.get("verdict") != "has a loophole":
        return None
    result = assessment.get("result") or {}
    tests = LOOPHOLE_TESTS.get(assessment["item"], ())
    if not tests:
        return {"status": "untestable today", "detail": UNTESTABLE_BECAUSE.get(assessment["item"], "")}
    if result.get("tool") in tests and result.get("verdict") in BOUND_VERDICTS:
        return {"status": BOUND_VERDICTS[result["verdict"]], "detail": str(result.get("summary", ""))[:400]}
    return {"status": "not tested against measurements", "detail": f"Test it with {' or '.join(tests)}."}


def item_for(count):
    """The argument a past-track entry examines: the arguments in turn, by how many past entries came before."""
    return AGAINST[count % len(AGAINST)]


def prompt_item(item):
    return {**{key: item[key] for key in ("id", "name", "claim", "standing", "assumptions", "checks")},
            "loophole_tests": list(LOOPHOLE_TESTS.get(item["id"], ())),
            "untestable_because": UNTESTABLE_BECAUSE.get(item["id"], "")}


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
                     "checked": bool(mine and mine.get("checked")), "history": dict(counts.get(item["id"], {})),
                     "loophole": loophole_status(mine) if mine else None})
    holds = [row for row in rows if row["verdict"] == "holds" and row["checked"]]
    loopholes = [row for row in rows if row["verdict"] == "has a loophole" and row["checked"]]
    examined = sum(1 for row in rows if row["verdict"])
    answer = ("Not proven either way. No argument against travel to the past has been shown to hold with every "
              "assumption closed, and no route has survived every argument and an experiment.")
    return {"question": "Is travel or signalling to the past possible?", "answer": answer,
            "examined": examined, "total": len(rows), "holds_checked": len(holds), "loopholes_checked": len(loopholes),
            "against": rows, "for": list(FOR), "observations": list(OBSERVATIONS)}

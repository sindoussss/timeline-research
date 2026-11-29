"""Check and fix: quick checks on a draft journal idea before it is saved.

Only mechanical mistakes count, the kind a scientist fixes before submitting: an input outside the
calculator's range, a formula with bad symbols or units, a new-physics formula that breaks before the
measurement test, or a check that cannot test the idea. A physics result (a throat that cannot stay open,
a k ruled out by measurements) is not a mistake, and the writer is told not to dodge it.
"""
import json
import re

import consistency
import experiments
import research


# An idea whose calculation failed on physics grounds is a dead end. A new idea that reruns the same calculation
# with about the same input, or says the same thing in other words, will die the same way.
DEAD_VERDICTS = ("ruled out", "outside known physics", "beyond today")
SAME_INPUT_FACTOR = 1.1        # Inputs within 10% count as the same calculation ...
WIDE_INPUT_FACTOR = 3          # ... or within a factor of 3 for inputs that span many orders of magnitude.
WIDE_INPUTS = frozenset({"throat_radius_m", "string_tension"})
SAME_WORDS = 0.6               # Share of content words two ideas must have in common to count as the same idea.
_STOPWORDS = frozenset("""about above after again against also because before being below between could does
from have into more most other over same such than that their them then there these they this those through under
until very what when where which while with would your using make makes made each only just""".split())


def failed_ideas(items):
    """Ideas whose lab calculation failed on physics grounds, from journal or scout entries (newest first)."""
    failed = []
    for item in items:
        result, entry = item.get("idea_result") or {}, item.get("entry") or {}
        if result.get("tool") and result.get("verdict") in DEAD_VERDICTS and not research.isnone(entry.get("idea", "")):
            label = f"{'scout idea' if item.get('source') == 'scout' else 'journal entry'} #{item.get('id')}"
            failed.append({"label": label, "idea": entry.get("idea", ""), "tool": result["tool"],
                           "value": entry.get("idea_value"), "formula": entry.get("idea_formula", ""),
                           "verdict": result["verdict"], "reason": str(result.get("summary", ""))[:220]})
    return failed


def _words(text):
    return {word for word in re.findall(r"[a-z]{4,}", str(text).casefold()) if word not in _STOPWORDS}


def _same_input(a, b, factor=SAME_INPUT_FACTOR):
    if type(a) not in (int, float) or type(b) not in (int, float):
        return False
    if a == 0 or b == 0:
        return a == b
    return (a > 0) == (b > 0) and max(abs(a), abs(b)) / min(abs(a), abs(b)) <= factor


def repeats(entry, failed):
    """A short note when the draft repeats a dead end, else an empty list."""
    if research.isnone(entry.get("idea", "")):
        return []
    tool, words = entry.get("idea_check"), _words(entry.get("idea", ""))
    formula = re.sub(r"\s+", "", str(entry.get("idea_formula", "")))
    for dead in failed:
        if tool == dead["tool"] and tool in research.NEW_PHYSICS_TOOLS:
            same = formula and formula == re.sub(r"\s+", "", str(dead["formula"]))
            why = "the same new-physics formula"
        elif tool == dead["tool"] and tool in research.IDEA_KNOBS:
            same = _same_input(entry.get("idea_value"), dead["value"],
                               WIDE_INPUT_FACTOR if research.IDEA_KNOBS[tool] in WIDE_INPUTS else SAME_INPUT_FACTOR)
            why = f"the same calculation ({tool}) with about the same input"
        else:
            same = False
        if not same:
            other = _words(dead["idea"])
            same = bool(words and other) and len(words & other) / len(words | other) >= SAME_WORDS
            why = "nearly the same idea in other words"
        if same:
            return [f"This repeats {dead['label']} ({why}), which the lab found {dead['verdict']}: {dead['reason']} "
                    "Running it again gives the same result. Propose a different mechanism, not new wording or a "
                    "slightly different input, or write none."]
    return []


# Formulas the writer types into its explanations, not only into idea_formula. The checker kept finding wrong units
# there, for example a Casimir-like density written as hbar/(c*r**4). Only program-style formulas with a physics
# symbol on the right are read, so a plain number with a unit word ("b = 1e-32 m") is never misread.
PROSE_FIELDS = ("learned", "open_question", "idea_test", "next_plan")
_PROSE_FORMULA = re.compile(r"(?<![\w*/.])([A-Za-z]\w{0,5})\s*=\s*(-?[A-Za-z0-9_.*/()+\- ]{3,160}?)(?=\s*(?:[,;:]|\.\s|\.$|$| \[|\s—|\s-\s|\s(?:and|so|which|where|for|with|gives|is|at|when|if)\b))")


_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_PROSE_SYMBOLS = (("ħ", "hbar"), ("ρ", "rho"), ("τ", "tau"), ("π", "pi"), ("ω", "omega"), ("·", "*"), ("×", "*"),
                  ("−", "-"), ("≲", "="), ("≤", "="), ("≈", "="), ("∼", "="), ("^", "**"), ("√", "sqrt"))


def _plain(text):
    """Maths notation as the writers type it (ħ/(c³τ⁴), |ρ| ≲ ...) in program syntax."""
    text = re.sub(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)", lambda m: "**" + m.group(1).translate(_SUPERSCRIPT), str(text))
    for old, new in _PROSE_SYMBOLS:
        text = text.replace(old, new)
    text = re.sub(r"\|\s*(\w+)\s*\|", r"\1", text)                    # |rho| -> rho
    # Products written without * ("hbar c") cannot be read safely; such formulas are skipped, never guessed.
    return re.sub(r"(\w)\s*\*\*\s*\(", r"\1**(", text)


def prose_formulas(entry):
    """Program-style formulas in the entry's text fields: [(field, formula)]."""
    found, seen = [], set()
    for field in PROSE_FIELDS:
        for symbol, expression in _PROSE_FORMULA.findall(_plain(entry.get(field, ""))):
            expression = expression.strip()
            if symbol not in experiments.FORMULA_SYMBOLS or not re.search(r"[*/]", expression) \
                    or not re.search(r"[A-Za-z]", re.sub(r"\b(?:pi|sqrt|exp|log|ln|sin|cos|tanh|atanh)\b|e[-+]?\d", "", expression)):
                continue
            formula = f"{symbol} = {expression}"
            if formula not in seen:
                seen.add(formula)
                found.append((field, formula))
    return found


def prose_formula_problems(entry):
    """Wrong units or a wrong numerical factor in a formula the writer typed into its text."""
    out = []
    for field, formula in prose_formulas(entry):
        data = experiments.run_formula_check(formula).get("data", {})
        summary = str(data.get("summary", ""))
        if data.get("verdict") == "wrong factor" or "has units of" in summary:
            out.append(f"In {field}, the formula {formula} is wrong: {summary[:260]} Correct it, or remove it if you "
                       "cannot; never state a formula the lab's units check rejects.")
    return out[:3]


def problems(entry, context=None, failed=()):
    """Mechanical mistakes in a draft entry's idea, as short sentences. Empty when there are none.

    context: the journal context, for this hour's track and new-physics check. failed: failed_ideas(...)."""
    if research.isnone(entry.get("idea", "")):
        return []
    found = repeats(entry, failed)
    found += prose_formula_problems(entry)
    tool, value = entry.get("idea_check"), entry.get("idea_value")
    formula = entry.get("idea_formula", "")
    context = context or {}
    if tool not in research.NEW_PHYSICS_TOOLS:
        aim = context.get("new_physics_check_this_hour")
        if context.get("track_this_hour") == "new physics" and aim in research.NEW_PHYSICS_TOOLS:
            law = research.KNOWN_CASIMIR_LAW if aim == research.NEW_PHYSICS_PAST else research.KNOWN_CLOCK_LAW
            found.append(f"This hour is the new-physics track: set idea_check to {aim} and idea_value to 0, and write "
                         f"idea_formula as {law} with one new term of pure-number strength k.")
            return found
        if re.search(r"\bk\b", str(formula)):
            found.append("The formula has a new strength k, which only new_physics (tau = ...) and new_physics_past "
                         "(rho = ...) can test. Use one of those checks, or remove k.")
    if tool in research.IDEA_KNOBS:
        key = research.IDEA_KNOBS[tool]
        field = experiments._TOOLS[tool][3][key]
        if type(value) not in (int, float) or not field["min"] <= value <= field["max"]:
            hint = " (3 or more for a stable orbit)" if tool == "black_hole_time" else ""
            found.append(f"idea_value {value} is outside what {tool} accepts. Change idea_value to a number from "
                         f"{field['min']:g} to {field['max']:g}{hint}: the {field['label'].lower()} in {field['unit']}.")
        found += consistency.mismatches(entry)      # The text and the calculation must describe the same case.
    if tool in ("wormhole_qei", "wormhole_bit") and type(value) in (int, float)             and 0 < value < experiments._PLANCK_LENGTH:
        found.append(f"idea_value {value} m is smaller than the Planck length ({experiments._PLANCK_LENGTH:.3g} m), "
                     "where no tested physics applies, so the check cannot say anything about it. Use a throat of "
                     "at least the Planck length, or accept that the idea stays at step 2.")
    if tool == "pctc_bit":
        found.append("pctc_bit only simulates Lloyd's postselected time loop and cannot show a bit received before it "
                     "was sent. Choose a check of a physical channel (wormhole_bit, no_signal_qubit or "
                     "new_physics_past), or keep pctc_bit and accept that the idea stays at step 2.")
    if tool == "ctc_qubit":
        found.append("ctc_qubit assumes the time loop already exists and cannot rule an idea out. Choose a check "
                     "of how the loop is made (casimir_throat, warp_wall_qei, gott_strings, kerr_ctc, time_machine_horizon or "
                     "new_physics_past), "
                     "or keep ctc_qubit and accept that the idea stays at step 2.")
    item = context.get("case_item_this_hour")
    if item and entry.get("nogo_verdict", "none") == "none":
        found.append(f"This hour examines \"{item.get('name')}\": set nogo_verdict to holds, "
                     "has a loophole or unclear, and explain it in learned.")
    tests = list((item or {}).get("loophole_tests") or [])
    if item and entry.get("nogo_verdict") == "has a loophole" and tests and tool not in tests:
        found.append(f"You say \"{item.get('name')}\" has a loophole. Test it against measurements: set idea_check to "
                     f"{' or '.join(tests)} (whichever tests the assumption your loophole breaks) and idea_value to the "
                     "size of the departure the loophole needs, or give a different verdict.")
    passages = context.get("evidence_passages") or []
    if passages:
        import corpus

        unknown = sorted(number for number in corpus.cited(entry) if not 1 <= number <= len(passages))
        if unknown:
            found.append(f"The entry cites {', '.join(f'[P{n}]' for n in unknown)}, but only [P1] to [P{len(passages)}] "
                         "were given. Cite only the evidence_passages listed.")
        if not corpus.cited({"learned": entry.get("learned", "")}):
            found.append("learned cites no passage. Base it on the evidence_passages and cite the ones you use as "
                         "[P1], or say plainly that it is your own reasoning.")
    if found and found[0].startswith("This repeats"):
        return found                       # Nothing else matters until the idea itself changes.
    if tool in research.NEW_PHYSICS_TOOLS:
        run = (experiments.run_negative_energy_check if tool == research.NEW_PHYSICS_PAST
               else experiments.run_new_physics_check)
        result = run(formula)
        data = result.get("data", {})
        reached_measurements = data.get("k_max") is not None or data.get("k_max_text") or \
            data.get("verdict") in ("passes", "not testable")
        if not reached_measurements:
            why = str(data.get("summary") or result.get("detail") or "it could not be read")[:400]
            found.append("The formula failed before the measurement test: " + why + " " + WRITING_TEXT)
    elif not research.isnone(formula) and not re.search(r"\bk\b", str(formula)):
        result = experiments.run_formula_check(formula)
        data = result.get("data", {})
        if data.get("verdict") != "units ok":
            why = str(data.get("summary") or result.get("detail") or "it could not be read")[:400]
            found.append("The formula failed the units check: " + why + " " + SYMBOLS_TEXT + " " + WRITING_TEXT)
        else:
            steps = experiments.run_derivation_steps(data.get("formula", formula), entry.get("idea_derivation"),
                                                     entry.get("idea_limit")).get("data", {})
            if steps.get("verdict") != "follows":
                found.append(str(steps.get("summary", "The derivation could not be checked."))[:400] + " "
                             + research.DERIVATION_TEXT)
    return found


SYMBOLS_TEXT = ("Use only these symbols: c G hbar (constants), M m (mass), r b L a R (distance, throat radius, length, "
                "Casimir plate gap, bubble radius; a is never acceleration), v (speed), t tau (time), E (energy), "
                "rho (energy density), omega (angular speed), x (pure number), and sqrt exp log ln sin cos tanh atanh pi. "
                "If the quantity you want has no symbol here, write the formula for one that does, or write none.")
WRITING_TEXT = ("Write every multiplication with * (G*a, not G a) and powers with ** (c**2), and use the names hbar, "
                "tau and rho rather than the symbols.")
FIX_ROUNDS = 2


FIX_PROMPT_BYTES = 10_000     # Instructions are about 7.8 KB; the rest holds rules and memory. The draft and mistakes come on top.


def fix_prompt(context, draft, found):
    """The writer's own prompt, its draft, and the mistakes to fix."""
    return (research.journal_prompt(context, FIX_PROMPT_BYTES)
            + "\nYour draft entry: " + json.dumps(draft, ensure_ascii=False)
            + "\nThe lab's quick checks found these mistakes in the draft:\n- " + "\n- ".join(found)
            + "\nReturn the whole entry again with EVERY one of these mistakes fixed: change each field named above "
            "as it says. Keep the same idea and its meaning. Do not change an input just to get past a physics limit.")


def assign_check(entry, context):
    """On the new-physics track the lab, not the writer, picks this hour's check. When the formula already gives
    that check's quantity (tau for the clock law, rho for the Casimir law), set the check; the idea is unchanged."""
    aim = (context or {}).get("new_physics_check_this_hour")
    if (context or {}).get("track_this_hour") != "new physics" or aim not in research.NEW_PHYSICS_TOOLS \
            or entry.get("idea_check") == aim or research.isnone(entry.get("idea", "")):
        return entry
    left = str(entry.get("idea_formula", "")).split("=")[0].strip()
    if left == ("rho" if aim == research.NEW_PHYSICS_PAST else "tau") and re.search(r"\bk\b", str(entry.get("idea_formula"))):
        return {**entry, "idea_check": aim, "idea_value": 0}
    return entry


def check_and_fix(draft, rewrite, rounds=FIX_ROUNDS, context=None, failed=()):
    """Return (entry to save, note or None). rewrite(current, found) returns a corrected entry or raises.

    Up to `rounds` fixes; each round sees the newest version and its remaining mistakes. The version with the
    fewest mistakes is saved."""
    assigned = assign_check(draft, context)
    if assigned is not draft:
        draft, set_by_lab = assigned, True
    else:
        set_by_lab = False
    found = problems(draft, context, failed)
    if not found:
        return draft, ({"problems": [], "fixed": True, "remaining": [], "rounds": 0, "check_set_by_lab": True}
                       if set_by_lab else None)
    if not found:
        return draft, None
    note = {"problems": found, "fixed": False, "remaining": found, "rounds": 0,
            "draft": dict(draft)}
    best, best_left, current, left = draft, found, draft, found
    for _ in range(rounds):
        try:
            current = rewrite(current, left)
        except (ValueError, RuntimeError, OSError) as error:
            note["error"] = str(error)[:200]
            break
        note["rounds"] += 1
        if (assigned := assign_check(current, context)) is not current:
            current, set_by_lab = assigned, True
        left = problems(current, context, failed)
        if len(left) <= len(best_left):
            best, best_left = current, left
        if not left:
            break
    note.update(fixed=not best_left, remaining=best_left, check_set_by_lab=set_by_lab)
    return best, note

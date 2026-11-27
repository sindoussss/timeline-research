"""Check and fix: quick checks on a draft journal idea before it is saved.

Only mechanical mistakes count, the kind a scientist fixes before submitting: an input outside the
calculator's range, a formula with bad symbols or units, a new-physics formula that breaks before the
measurement test, or a check that cannot test the idea. A physics result (a throat that cannot stay open,
a k ruled out by measurements) is not a mistake, and the writer is told not to dodge it.
"""
import json
import re

import experiments
import research


def problems(entry, context=None):
    """Mechanical mistakes in a draft entry's idea, as short sentences. Empty when there are none.

    context: the journal context, for this hour's track and new-physics check."""
    if research.isnone(entry.get("idea", "")):
        return []
    found = []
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
    if tool == "ctc_qubit":
        found.append("ctc_qubit assumes the time loop already exists and cannot rule an idea out. Choose a check "
                     "of how the loop is made (wormhole_qei, casimir_throat, warp_wall_qei or new_physics_past), "
                     "or keep ctc_qubit and accept that the idea stays at step 2.")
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
    return found


SYMBOLS_TEXT = ("Use only these symbols: c G hbar (constants), M m (mass), r b L a R (distance, throat radius, length, "
                "Casimir plate gap, bubble radius; a is never acceleration), v (speed), t tau (time), E (energy), "
                "rho (energy density), omega (angular speed), x (pure number), and sqrt exp log ln sin cos tanh atanh pi. "
                "If the quantity you want has no symbol here, write the formula for one that does, or write none.")
WRITING_TEXT = ("Write every multiplication with * (G*a, not G a) and powers with ** (c**2), and use the names hbar, "
                "tau and rho rather than the symbols.")
FIX_ROUNDS = 2


FIX_PROMPT_BYTES = 7_000      # Room for the draft and the mistakes; rules are kept before other background.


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


def check_and_fix(draft, rewrite, rounds=FIX_ROUNDS, context=None):
    """Return (entry to save, note or None). rewrite(current, found) returns a corrected entry or raises.

    Up to `rounds` fixes; each round sees the newest version and its remaining mistakes. The version with the
    fewest mistakes is saved."""
    assigned = assign_check(draft, context)
    if assigned is not draft:
        draft, set_by_lab = assigned, True
    else:
        set_by_lab = False
    found = problems(draft, context)
    if not found:
        return draft, ({"problems": [], "fixed": True, "remaining": [], "rounds": 0, "check_set_by_lab": True}
                       if set_by_lab else None)
    if not found:
        return draft, None
    note = {"problems": found, "fixed": False, "remaining": found, "rounds": 0,
            "draft": {key: draft.get(key) for key in ("idea", "idea_check", "idea_value", "idea_formula")}}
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
        left = problems(current, context)
        if len(left) <= len(best_left):
            best, best_left = current, left
        if not left:
            break
    note.update(fixed=not best_left, remaining=best_left, check_set_by_lab=set_by_lab)
    return best, note

"""The idea ladder: a plain-language measure of how far each journal idea has got.

Steps 1-5 are checked automatically. Steps 6-8 need people and experiments, so the lab never
marks them as reached. Reaching step 5 means "worth showing a physicist", never "a discovery".
"""

from experiments import _PLANCK_LENGTH

STEPS = (
    (1, "Idea written down", "Qwen proposed an idea in the journal."),
    (2, "Makes sense", "Its units add up and its numbers are not nonsense."),
    (3, "Survives known limits", "A lab calculation did not rule it out."),
    (4, "A bigger AI found no mistake", "The teacher model says the idea holds up against known physics."),
    (5, "Might be new", "The teacher model does not recognise it as already known. Not verified."),
    (6, "Makes a testable prediction", "Needs a person: a prediction that differs from today's physics and could be measured."),
    (7, "An expert agrees", "Needs a person: a physicist reads it and finds no flaw."),
    (8, "Confirmed by experiment", "Needs a laboratory measurement. Only this step is a discovery."),
)
AUTOMATIC_STEPS = 5
FUTURE_TOOLS = ("time_jump_energy", "relativistic_rocket", "light_sail", "black_hole_time")
WORTH_SHOWING = 5
# The time-loop paradox check assumes a loop already exists, and Deutsch's rule finds a consistent state for every
# qubit rotation, so it can never rule an idea out. It cannot lift an idea to "survives known limits" on its own.
LOOP_ONLY_TOOLS = ("ctc_qubit", "pctc_bit")
LOOP_ONLY_TEXT = ("Its only calculation was the time-loop paradox check, which cannot rule an idea out: it assumes "
                  "the loop already exists, and Deutsch's rule finds a consistent quantum state for every case. To "
                  "reach step 3 a past idea must pass a check of how the loop is made: casimir_throat, "
                  "warp_wall_qei, gott_strings, kerr_ctc, time_machine_horizon or new_physics_past.")
WORMHOLE_TOOLS = ("wormhole_qei", "wormhole_bit")
SIMULATION_TEXT = ("Its only calculation was a simulation of Lloyd's postselected time loop. A simulation keeps the "
                   "runs that work after both times have passed, so it never shows a bit received before it was sent. "
                   "To reach step 3 the idea needs a check of a physical channel, such as wormhole_bit, or new physics.")


def _isnone(value):
    return str(value or "").casefold().strip(" .") in ("", "none")


def climb(item, teacher_result, novelty=None, judge=None):
    """Return the ladder position of one journal entry's idea.

    item: a journal entry as Research.entries() returns it. teacher_result: the teacher's journal check, or None.
    judge: None when no Gemini judge is configured, {"pending": True} while waiting, else its verdict.
    """
    entry = item.get("entry") or {}
    idea = " ".join(str(entry.get("idea", "")).split())
    if _isnone(idea):
        return None
    result = item.get("idea_result") or {}
    formula = result.get("formula") or {}
    tool_ran = bool(result.get("tool")) and result.get("status") not in (None, "not run")
    tool_verdict = result.get("verdict") if result.get("tool") else None
    throat = (result.get("inputs") or {}).get("throat_radius_m")
    if result.get("tool") in WORMHOLE_TOOLS and isinstance(throat, (int, float)) and throat < _PLANCK_LENGTH:
        tool_verdict = "outside known physics"

    level, stopped, waiting = 1, None, None
    # Step 2: units and numbers make sense.
    if formula:
        derivation = result.get("derivation")
        if formula.get("verdict") == "units ok" and derivation and derivation.get("verdict") != "follows":
            stopped = ("It gives no derivation the lab can check: " if derivation.get("verdict") == "missing"
                       else "Its derivation does not hold: ") + str(derivation.get("summary", ""))
        elif formula.get("verdict") == "units ok":
            level = 2
        elif formula.get("verdict") == "wrong factor":
            stopped = "Its formula has the wrong size: " + str(formula.get("summary", ""))
        else:
            stopped = "Its formula does not make sense: " + str(formula.get("summary", "the check failed."))
    elif tool_ran and result.get("status") == "pass":
        level = 2
    elif result:
        stopped = "The lab could not check it: " + str(result.get("summary", "no usable formula or calculation."))
    else:
        stopped = "It has no formula or calculation the lab can check."
    # Step 3: survives the calculators.
    if level == 2 and not stopped:
        if not tool_ran:
            stopped = "No lab calculation tested it against known limits."
        elif tool_verdict in ("ruled out", "check failed"):
            stopped = "A lab calculation ruled it out: " + str(result.get("summary", ""))
        elif tool_verdict == "outside known physics":
            stopped = "It works below the Planck length, where no tested physics applies: " + str(result.get("summary", ""))
        elif tool_verdict == "not testable":
            stopped = "No measurement in the lab's table can test it: " + str(result.get("summary", ""))
        elif tool_verdict == "beyond today":
            stopped = "A lab calculation says it is beyond today's means: " + str(result.get("summary", ""))
        elif tool_verdict == "bounded":
            # The loophole fits under the measured bound, but staying allowed is not the same as sending a bit back.
            stopped = "Measurements leave room for this loophole only below a bound: " + str(result.get("summary", ""))
        elif result.get("tool") in LOOP_ONLY_TOOLS:
            stopped = SIMULATION_TEXT if result.get("tool") == "pctc_bit" else LOOP_ONLY_TEXT
        else:
            level = 3
    # Steps 4 and 5: the teacher, and the independent Gemini judge when one is configured.
    if level == 3 and not stopped:
        if not teacher_result:
            waiting = "Waiting for the teacher to check it."
        elif teacher_result.get("idea_holds") == "no":
            stopped = "The teacher found a problem: " + str(teacher_result.get("idea_assessment")
                                                           or teacher_result.get("physics_errors", ""))
        elif teacher_result.get("idea_holds") != "yes":
            waiting = "The teacher's check is older than this ladder and did not judge the idea."
        elif judge and judge.get("pending"):
            waiting = "Waiting for the Gemini judge (an independent second opinion that searches Google)."
        elif judge and judge.get("idea_holds") == "no":
            stopped = "The Gemini judge found a problem: " + str(judge.get("reason", ""))
        else:
            level = 4
            opinions = (("The teacher", teacher_result.get("idea_is_known"), ""),
                        ("A search of earlier papers", (novelty or {}).get("idea_is_known"),
                         (novelty or {}).get("closest_work", "")),
                        ("The Gemini judge, using Google Search", (judge or {}).get("idea_is_known"),
                         (judge or {}).get("closest_work", "")))
            for who, known, closest in opinions:
                if known in ("well known", "probably known"):
                    stopped = f"{who} says this idea is {known}" + (f": {closest}" if closest else ".")
                    break
            if not stopped:
                # Step 5 needs a real search of earlier papers; a model's memory alone is not enough.
                if novelty is None:
                    waiting = "Waiting for the search of earlier papers."
                elif (teacher_result.get("idea_is_known") == "possibly new"
                        and novelty.get("idea_is_known") == "possibly new"
                        and (judge is None or judge.get("idea_is_known") == "possibly new")):
                    level = 5
                else:
                    waiting = "Not every reviewer judged whether it is new."
    name = STEPS[level - 1][1]
    if level == WORTH_SHOWING:
        status = "Worth showing a physicist. This is not a discovery: steps 6 to 8 need people and experiments."
    elif stopped:
        status = f"Stopped at step {level}: {stopped}"
    elif waiting:
        status = f"At step {level}. {waiting}"
    else:
        status = f"At step {level}."
    source = item.get("source", "journal")
    track = entry.get("track") or ("new physics" if result.get("tool") in ("new_physics", "new_physics_past")
                                   else "future" if result.get("tool") in FUTURE_TOOLS else "past")
    return {"entry": item.get("id"), "at": item.get("at"), "idea": idea[:320], "source": source, "track": track,
            "label": f"scout idea #{item.get('id')}" if source == "scout" else f"journal entry #{item.get('id')}",
            "novelty": novelty, "judge": judge if judge and not judge.get("pending") else None,
            "formula": entry.get("idea_formula") if not _isnone(entry.get("idea_formula")) else None,
            "level": level, "name": name, "stopped": stopped, "waiting": waiting, "status": status,
            "worth_showing": level >= WORTH_SHOWING}


def best(ladders):
    """The highest idea, newest first among equals."""
    ladders = [ladder for ladder in ladders if ladder]
    return max(ladders, key=lambda ladder: (ladder["level"], str(ladder.get("at") or ""))) if ladders else None


def plain_summary(ladder, item, teacher_result):
    """A one-page, plain-English summary to show a physicist. Honest about what is not verified."""
    result = item.get("idea_result") or {}
    lines = [
        f"# Idea from TimeLine ({ladder.get('label', 'journal entry ' + str(ladder['entry']))})",
        "",
        "This idea was produced by an AI model (the local Qwen3 4B or the cloud idea scout) and passed the lab's "
        "automatic checks. "
        "It is **not** a discovery. Steps 6 to 8 below have not been done.",
        "",
        "## The idea",
        "",
        ladder["idea"],
        "",
    ]
    if ladder["formula"]:
        lines.extend(["## Formula", "", f"`{ladder['formula']}`", ""])
    lines.extend(["## What the lab checked", ""])
    if result.get("formula"):
        lines.append("- Formula check: " + str(result["formula"].get("summary", "")))
    if result.get("tool"):
        lines.append("- Calculation: " + str(result.get("summary", "")))
    if teacher_result:
        lines.append("- Teacher model (openai/gpt-oss-120b): " + str(teacher_result.get("idea_assessment", "")))
    judge = ladder.get("judge")
    if judge:
        lines.append("- Independent Gemini judge (with Google Search): " + str(judge.get("reason", "")))
        lines.append("  Closest earlier work it found: " + str(judge.get("closest_work", "")))
        lines.extend(f"  - [{source['title']}]({source['url']})" for source in judge.get("sources", [])[:4])
    lines.extend(["", "## The ladder", ""])
    for number, name, meaning in STEPS:
        mark = "passed" if number <= ladder["level"] else "not done"
        lines.append(f"{number}. {name}: {mark}. {meaning}")
    lines.extend([
        "", "## Questions for a physicist", "",
        "- Is this idea already known, perhaps under another name?",
        "- Does it make a prediction that differs from established physics and could be measured?",
        "- What is the most likely flaw?",
        "",
    ])
    return "\n".join(lines)

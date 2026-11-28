"""Self-check: the writer sees what the lab's own checks say about its draft, and revises once before saving.

A physicist writes a line, works it out, and fixes the line if the working shows it wrong. Until now the journal
writer handed in its entry and only learned the results the next hour. Here the lab runs the draft's checks in
the sandbox first (the idea's calculation, the new-physics test, the formula check and the derivation check),
without recording them, and gives the results back with the draft. The writer may revise once. The revision is
kept only if it passes the quick checks at least as well as the draft; otherwise the draft is saved unchanged.
The saved entry's checks then run and are recorded as usual. Costs one extra call per entry.
"""
import json

import experiments
import research

REVISED_FIELDS = ("learned", "open_question", "next_plan", "idea", "idea_test", "idea_formula", "idea_derivation",
                  "idea_limit", "idea_check", "idea_value", "nogo_verdict")


def preview(entry, verdict_of):
    """The draft's checks, run in the sandbox and not recorded: [{"check", "verdict", "summary"}].
    verdict_of(tool, data) turns a calculator's result into a verdict word (lab.idea_verdict)."""
    if research.isnone(entry.get("idea", "")):
        return []
    results = []
    tool, formula = entry.get("idea_check"), entry.get("idea_formula", "")
    if tool in research.NEW_PHYSICS_TOOLS:
        run = (experiments.run_negative_energy_check if tool == research.NEW_PHYSICS_PAST
               else experiments.run_new_physics_check)
        data = run(formula).get("data", {})
        results.append({"check": tool, "verdict": data.get("verdict", "check failed"),
                        "summary": str(data.get("summary", ""))[:500]})
        return results
    if tool in research.IDEA_KNOBS:
        outcome = experiments.run_experiment(tool, {research.IDEA_KNOBS[tool]: entry.get("idea_value")})
        data = outcome.get("data", {})
        results.append({"check": tool,
                        "verdict": verdict_of(tool, data) if outcome.get("status") == "pass" else "check failed",
                        "summary": str(data.get("summary") or outcome.get("detail", ""))[:500]})
    if not research.isnone(formula):
        data = experiments.run_formula_check(formula).get("data", {})
        results.append({"check": "formula", "verdict": data.get("verdict", "unreadable"),
                        "summary": str(data.get("summary", ""))[:400]})
        if data.get("verdict") == "units ok":
            steps = experiments.run_derivation_steps(data.get("formula", formula), entry.get("idea_derivation"),
                                                     entry.get("idea_limit")).get("data", {})
            results.append({"check": "derivation", "verdict": steps.get("verdict", "missing"),
                            "summary": str(steps.get("summary", ""))[:400]})
    return results


def revise_prompt(context, draft, results, limit):
    return (research.journal_prompt(context, limit)
            + "\nYour draft entry: " + json.dumps(draft, ensure_ascii=False)
            + "\nBefore saving, the lab ran your draft's own checks: " + json.dumps(results, ensure_ascii=False)
            + "\nRevise the entry so its reasoning follows from these results, as a physicist corrects a page after "
              "working it out. If a check rules the idea out or puts it outside known physics, say so plainly in "
              "learned, then either keep the idea (it will be recorded as ruled out, which is a real result) or "
              "replace it with a different mechanism. If the formula has the wrong units or the wrong number in "
              "front, or the derivation does not hold, fix it. Never change idea_value or the formula only to get "
              "past a physical limit. If the checks support the draft, return it unchanged. Return the whole entry.")


def changed_fields(before, after):
    """Fields the revision changed. An optional field that is missing counts as 'none', as parsing reads it."""
    value = lambda entry, field: entry.get(field, "none" if field in research.OPTIONAL_JOURNAL_FIELDS else None)
    return [field for field in REVISED_FIELDS if value(before, field) != value(after, field)]

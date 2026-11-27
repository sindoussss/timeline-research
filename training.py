"""Training examples for a later fine-tune of the local Qwen model, rebuilt from the lab's own records.

Nothing here trains a model. It keeps only work that passed the lab's checks, in the chat format most
fine-tuning tools read, so the data is ready if a fine-tune is wanted later:

- journal: entries with an idea, which the teacher agreed with, whose idea calculation ran and whose formula
  passed the checks (an idea that a calculation ruled out still counts: that is honest work);
- ledger: paper classifications as the teacher (gpt-oss-120b) answered them, which is what Qwen should write.

Files: training/qwen-journal.jsonl, training/qwen-ledger.jsonl and training/summary.json in the data directory.
"""
import json
import os
from pathlib import Path

import research

GOAL = 300      # Roughly the number of good examples a small LoRA fine-tune needs.
JOURNAL_KEYS = set(research.JOURNAL_SCHEMA["properties"])


def journal_example_ok(entry, result, teacher):
    """(keep, reason) for one journal entry."""
    if set(entry) != JOURNAL_KEYS:
        return False, "written in an older format"
    if not teacher:
        return False, "not checked by the teacher yet"
    if teacher.get("verdict") != "agree":
        return False, "the teacher found errors"
    if research.isnone(entry.get("idea", "")):
        return False, "it has no idea (Qwen should learn to propose one)"
    if not result:
        return False, "its idea was never checked"
    if result.get("status") != "pass" or result.get("verdict") in (None, "check failed"):
        return False, "its idea check did not run"
    if result.get("tool") in research.NEW_PHYSICS_TOOLS and result.get("verdict") == "ruled out" \
            and result.get("k_max") is None and not result.get("k_max_text"):
        return False, "its new-physics formula broke before the measurement test"
    if not research.isnone(entry.get("idea_formula", "") or "none"):
        formula = (result or {}).get("formula")
        if not formula or formula.get("verdict") == "ruled out":
            return False, "its formula failed the units check"
    return True, "passed every check"


def _chat(prompt, answer, source):
    return {"messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}],
            "source": source}


def collect(db, lock):
    """All examples that pass the gate, plus the reasons other journal entries were left out."""
    with lock:
        teacher = {(kind, str(ref)): json.loads(result) for kind, ref, result in
                   db.execute("SELECT kind, ref, result FROM teacher_checks WHERE kind IN ('journal','ledger')")}
        journal = db.execute("SELECT id, entry, context, idea_result FROM journal ORDER BY id").fetchall()
        papers = {str(row[0]): json.loads(row[1]) for row in db.execute("SELECT id, json FROM papers")}
    journal_examples, skipped = [], {}
    for row in journal:
        entry, context = json.loads(row[1]), json.loads(row[2])
        result = json.loads(row[3]) if row[3] else None
        keep, reason = journal_example_ok(entry, result, teacher.get(("journal", str(row[0]))))
        if keep:
            journal_examples.append(_chat(research.journal_prompt(context), entry, f"journal entry #{row[0]}"))
        else:
            skipped[reason] = skipped.get(reason, 0) + 1
    ledger_examples = []
    for (kind, ref), result in sorted(teacher.items()):
        paper = papers.get(ref)
        if kind == "ledger" and paper and paper.get("abstract") and result.get("corrected"):
            ledger_examples.append(_chat(research.ledger_prompt(paper), result["corrected"],
                                         f"paper {ref}, teacher {result['verdict']}d"))
    return journal_examples, ledger_examples, skipped


def _write(path, lines):
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
    os.replace(temporary, path)


def export(db, lock, directory):
    """Rebuild the training files; returns the summary shown on the dashboard."""
    journal_examples, ledger_examples, skipped = collect(db, lock)
    folder = Path(directory) / "training"
    folder.mkdir(exist_ok=True)
    _write(folder / "qwen-journal.jsonl", journal_examples)
    _write(folder / "qwen-ledger.jsonl", ledger_examples)
    summary = {"journal": len(journal_examples), "ledger": len(ledger_examples), "goal": GOAL,
               "journal_skipped": skipped, "folder": str(folder)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

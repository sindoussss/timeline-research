"""Training examples for a later fine-tune of the local Qwen model, rebuilt from the lab's own records.

Nothing here trains a model. It keeps only work that passed the lab's checks, in the chat format most
fine-tuning tools read, so the data is ready if a fine-tune is wanted later:

- journal: entries with an idea, which the teacher agreed with, whose idea calculation ran and whose formula
  passed the checks (an idea that a calculation ruled out still counts: that is honest work);
- ledger: paper classifications as the teacher (gpt-oss-120b) answered them, which is what Qwen should write.

It also keeps what the checks caught, as "do not do this" examples, because a small model learns as much from
labelled mistakes as from good answers:

- qwen-journal-kto.jsonl: every judged journal entry, labelled good (true) or bad (false), in the unpaired format
  that KTO fine-tuning reads. Bad means the teacher found errors, the formula had wrong units or the wrong number
  in front, the derivation failed, or a simulation was the idea's only test;
- qwen-journal-pairs.jsonl: preference pairs for DPO, where check-and-fix caught a draft (a repeat of a dead end,
  a wrong factor, a missing derivation) and the writer fixed it: the fixed entry is "chosen", the draft "rejected".

The hidden-answer benchmark is never used for training, so it stays a fair test of whatever model comes out.

Files: training/qwen-journal.jsonl, training/qwen-ledger.jsonl, training/qwen-journal-kto.jsonl,
training/qwen-journal-pairs.jsonl and training/summary.json in the data directory.
"""
import json
import os
from pathlib import Path

import research

GOAL = 300      # Roughly the number of good examples a small LoRA fine-tune needs.
NEGATIVE_GOAL = 100   # And enough labelled mistakes for the model to learn what to avoid.
JOURNAL_KEYS = set(research.JOURNAL_SCHEMA["properties"])
# Reasons an entry is a labelled mistake ("do not do this"). Other skipped entries are simply unjudged.
MISTAKES = ("the teacher found errors", "its formula failed the units check", "its formula has the wrong size",
            "its derivation failed", "a simulation was its only test")
PROMPT_ONLY_KEYS = ("draft_check", "written_by")      # Context notes added after writing; never part of the prompt.


def _complete(entry):
    """Entries written before the derivation fields existed are read with them set to 'none'."""
    return {**{key: "none" for key in research.OPTIONAL_JOURNAL_FIELDS}, **entry}


def journal_example_ok(entry, result, teacher):
    """(keep, reason) for one journal entry."""
    entry = _complete(entry)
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
    if result.get("tool") in research.SIMULATION_TOOLS:
        return False, "a simulation was its only test"
    if result.get("status") != "pass" or result.get("verdict") in (None, "check failed"):
        return False, "its idea check did not run"
    if result.get("tool") in research.NEW_PHYSICS_TOOLS and result.get("verdict") == "ruled out" \
            and result.get("k_max") is None and not result.get("k_max_text"):
        return False, "its new-physics formula broke before the measurement test"
    if not research.isnone(entry.get("idea_formula", "") or "none"):
        formula = (result or {}).get("formula")
        if not formula or formula.get("verdict") == "ruled out":
            return False, "its formula failed the units check"
        if formula.get("verdict") == "wrong factor":
            return False, "its formula has the wrong size"
        if (result.get("derivation") or {}).get("verdict") not in (None, "follows"):
            return False, "its derivation failed"
    return True, "passed every check"


def _prompt(context):
    return research.journal_prompt({key: value for key, value in context.items() if key not in PROMPT_ONLY_KEYS})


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
    journal_examples, labelled, pairs, skipped = [], [], [], {}
    for row in journal:
        entry, context = _complete(json.loads(row[1])), json.loads(row[2])
        result = json.loads(row[3]) if row[3] else None
        keep, reason = journal_example_ok(entry, result, teacher.get(("journal", str(row[0]))))
        prompt, source = _prompt(context), f"journal entry #{row[0]}"
        if keep:
            journal_examples.append(_chat(prompt, entry, source))
        else:
            skipped[reason] = skipped.get(reason, 0) + 1
        if keep or reason in MISTAKES:
            labelled.append({"prompt": [{"role": "user", "content": prompt}],
                             "completion": [{"role": "assistant", "content": json.dumps(entry, ensure_ascii=False)}],
                             "label": keep, "reason": reason, "source": source})
        note = context.get("draft_check") or {}
        draft = note.get("draft") or {}
        if note.get("fixed") and note.get("problems") and set(_complete(draft)) == JOURNAL_KEYS and draft != entry:
            pairs.append({"prompt": [{"role": "user", "content": prompt}],
                          "chosen": [{"role": "assistant", "content": json.dumps(entry, ensure_ascii=False)}],
                          "rejected": [{"role": "assistant", "content": json.dumps(_complete(draft), ensure_ascii=False)}],
                          "why_rejected": note["problems"][0][:300], "source": source})
    ledger_examples = []
    for (kind, ref), result in sorted(teacher.items()):
        paper = papers.get(ref)
        if kind == "ledger" and paper and paper.get("abstract") and result.get("corrected"):
            ledger_examples.append(_chat(research.ledger_prompt(paper), result["corrected"],
                                         f"paper {ref}, teacher {result['verdict']}d"))
    return journal_examples, ledger_examples, skipped, labelled, pairs


def _write(path, lines):
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
    os.replace(temporary, path)


def export(db, lock, directory):
    """Rebuild the training files; returns the summary shown on the dashboard."""
    journal_examples, ledger_examples, skipped, labelled, pairs = collect(db, lock)
    folder = Path(directory) / "training"
    folder.mkdir(exist_ok=True)
    _write(folder / "qwen-journal.jsonl", journal_examples)
    _write(folder / "qwen-ledger.jsonl", ledger_examples)
    _write(folder / "qwen-journal-kto.jsonl", labelled)
    _write(folder / "qwen-journal-pairs.jsonl", pairs)
    mistakes = sum(1 for line in labelled if not line["label"])
    ready = len(journal_examples) >= GOAL and mistakes + len(pairs) >= NEGATIVE_GOAL
    summary = {"journal": len(journal_examples), "ledger": len(ledger_examples), "goal": GOAL,
               "mistakes": mistakes, "pairs": len(pairs), "negative_goal": NEGATIVE_GOAL, "ready": ready,
               "readiness": ("Enough checked examples for a first fine-tune. Train it outside the lab and keep it "
                             "only if the hidden-answer benchmark improves." if ready else
                             f"Not enough yet: {len(journal_examples)} of {GOAL} good journal examples and "
                             f"{mistakes + len(pairs)} of {NEGATIVE_GOAL} labelled mistakes. A fine-tune on less "
                             "would mostly copy the few examples it has."),
               "journal_skipped": skipped, "folder": str(folder)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

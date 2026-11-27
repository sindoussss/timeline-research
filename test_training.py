import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import training
from lab import Lab
from test_research import JOURNAL

ENTRY = {**json.loads(JOURNAL), "idea": "Hold a throat open with Casimir plates.", "idea_formula": "none"}
CHECKED = {"status": "pass", "verdict": "ruled out", "tool": "wormhole_qei", "summary": "Too short."}
AGREE, DISAGREE = {"verdict": "agree"}, {"verdict": "disagree"}


class GateTests(unittest.TestCase):
    def test_only_checked_work_with_an_idea_is_kept(self):
        cases = [
            (ENTRY, CHECKED, AGREE, True),                                    # Ruled out by a calculation: still honest.
            (ENTRY, CHECKED, DISAGREE, False),
            (ENTRY, CHECKED, None, False),
            ({**ENTRY, "idea": "none"}, None, AGREE, False),
            (ENTRY, None, AGREE, False),
            (ENTRY, {**CHECKED, "verdict": "check failed"}, AGREE, False),
            ({**ENTRY, "idea_formula": "a = 2*E/(c*m)"}, {**CHECKED, "formula": {"verdict": "ruled out"}}, AGREE, False),
            ({**ENTRY, "idea_formula": "rho = -hbar*c/b**4"}, {**CHECKED, "formula": {"verdict": "units ok"}}, AGREE, True),
            (ENTRY, {**CHECKED, "tool": "new_physics", "k_max": None}, AGREE, False),
            ({key: value for key, value in ENTRY.items() if key != "idea_formula"}, CHECKED, AGREE, False),
        ]
        for entry, result, teacher, keep in cases:
            with self.subTest(entry=entry.get("idea_formula"), result=result, teacher=teacher):
                self.assertEqual(training.journal_example_ok(entry, result, teacher)[0], keep)

    def test_export_writes_chat_examples(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.research.save_entry("2026-01-01T00:00:00+00:00", ENTRY, {"track_this_hour": "past"}, 0)
            entry_id = lab.research.last_entry()["id"]
            lab.research.attach_idea_result(entry_id, CHECKED)
            with lab.db:
                lab.db.execute("INSERT INTO teacher_checks(at,kind,ref,verdict,result,model) VALUES (?,?,?,?,?,?)",
                               ("now", "journal", str(entry_id), "agree", json.dumps(AGREE), "test"))
            lab._export_training()
            self.assertEqual(lab.training["journal"], 1)
            self.assertEqual(lab.snapshot()["training"]["journal"], 1)
            line = json.loads((Path(directory) / "training" / "qwen-journal.jsonl").read_text(encoding="utf-8"))
            self.assertEqual([m["role"] for m in line["messages"]], ["user", "assistant"])
            self.assertIn("track_this_hour", line["messages"][0]["content"])
            self.assertEqual(json.loads(line["messages"][1]["content"])["idea"], ENTRY["idea"])


if __name__ == "__main__":
    unittest.main()

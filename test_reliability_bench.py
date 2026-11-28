import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import experiments
import reliability_bench as bench
import teacher
from lab import Lab, timestamp


def perfect(case):
    if case["kind"] == "derive":
        return {"answer": case["reference"], "verdict": "not applicable", "reason": "-"}
    if case["kind"] == "compute":
        return {"answer": f"{case['answer']:.6g}", "verdict": "not applicable", "reason": "-"}
    return {"answer": "-", "verdict": case["truth"], "reason": "-"}


class CaseTests(unittest.TestCase):
    def test_answer_keys_agree_with_the_derivation_checker(self):
        for seed in range(12):
            for case in bench.make_cases(seed):
                if case["kind"] == "detect":
                    verdict = experiments.run_derivation_check(case["shown"], case["reference"])["data"]["verdict"]
                    self.assertEqual(verdict == "follows", case["truth"] == "correct", case)

    def test_questions_change_between_runs_and_never_reveal_answers(self):
        first, second = bench.make_cases(1), bench.make_cases(2)
        self.assertNotEqual([c["question"] for c in first], [c["question"] for c in second])
        for case in first:
            text = bench.prompt(case, ["rule: something"])
            if case["kind"] == "derive":          # The reference formula is never shown.
                self.assertNotIn(case["reference"], text)
            if case["kind"] == "compute":         # Nor the expected number.
                self.assertNotIn(f"{case['answer']:.3g}", text)
            self.assertNotIn("truth", text)

    def test_grading(self):
        cases = bench.make_cases(3)
        self.assertTrue(all(bench.grade(c, perfect(c)) for c in cases))
        derive = next(c for c in cases if c["id"] == "sr_clock")
        self.assertTrue(bench.grade(derive, {"answer": "tau = t*sqrt((c**2 - v**2)/c**2)"}))   # Equivalent form.
        self.assertFalse(bench.grade(derive, {"answer": "tau = t*sqrt(1 + v**2/c**2)"}))
        self.assertFalse(bench.grade(derive, {"answer": "__import__('os')"}))


class RunTests(unittest.TestCase):
    def run_bench(self, lab, answer):
        done = []
        with patch.object(bench, "CALL_GAP_SECONDS", 0), patch.object(bench, "CHUNK_SIZE", 1000):
            lab.bench.start(answer, lambda: ["unverified advice: something"], lambda r, p: done.append((r, p)), timestamp())
            lab.bench.thread.join(timeout=300)
        return done

    def test_scores_are_saved_and_memory_is_compared(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            cases = {c["question"]: c for c in bench.make_cases(0)}

            def answer(text):
                case = next(c for q, c in cases.items() if q in text)
                return json.dumps(perfect(case))

            with patch.object(bench, "make_cases", lambda seed: list(cases.values())):
                done = self.run_bench(lab, answer)
            result, _ = done[0]
            self.assertEqual((result["score_with"], result["score_without"]), (1.0, 1.0))
            self.assertFalse(lab.bench.due())
            self.assertEqual(lab.snapshot()["reliability"]["runs"][0]["with_memory"], 1.0)

    def test_memory_that_makes_answers_worse_retires_recent_advice(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.research.add_memory("advice", "Entanglement can carry a bit if you are clever.", "teacher", "2026-01-05")
            cases = {c["question"]: c for c in bench.make_cases(0)}

            def answer(text):
                case = next(c for q, c in cases.items() if q in text)
                return json.dumps(perfect(case)) if "lab's memory" not in text else json.dumps({"answer": "0", "verdict": "supported"})

            with patch.object(bench, "make_cases", lambda seed: list(cases.values())), \
                    patch.object(bench, "CALL_GAP_SECONDS", 0), patch.object(bench, "CHUNK_SIZE", 1000), \
                    patch.object(lab.teacher, "_call", side_effect=lambda t, *a, **k: (answer(t), 0)):
                lab._start_bench()
                lab.bench.thread.join(timeout=300)
            self.assertEqual(lab.research.memory_block(count_use=False), [])   # The advice was retired.
            self.assertTrue(any("Memory made answers worse" in e["text"] for e in lab.snapshot()["events"]))


class PartsTests(unittest.TestCase):
    def test_55_questions_of_five_kinds(self):
        cases = bench.make_cases(9)
        self.assertEqual(len(cases), 55)
        self.assertEqual({c["kind"] for c in cases}, set(bench.KINDS))
        self.assertEqual(len({c["id"] for c in cases}), 55)

    def test_a_run_is_asked_in_parts_on_different_days(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            cases = {c["question"]: c for c in bench.make_cases(0)}
            asked, done = [], []

            def answer(text):
                asked.append(text)
                return json.dumps(perfect(next(c for q, c in cases.items() if q in text)))

            with patch.object(bench, "make_cases", lambda seed: list(cases.values())), \
                    patch.object(bench, "CALL_GAP_SECONDS", 0):
                lab.bench.start(answer, lambda: [], lambda r, p: done.append(r), timestamp())
                lab.bench.thread.join(timeout=300)
                self.assertEqual((len(asked), done), (2 * bench.CHUNK_SIZE, []))     # One part, both arms.
                self.assertFalse(lab.bench.due())                                   # The next part waits a day.
                self.assertEqual(lab.bench.summary()["in_progress"], {"done": bench.CHUNK_SIZE, "total": 55})
                self.assertTrue(lab.bench.due(now=lab.bench.partial()["next_at"] + 1))
                for _ in range(2):
                    lab.bench.start(answer, lambda: [], lambda r, p: done.append(r), timestamp())
                    lab.bench.thread.join(timeout=300)
            self.assertEqual(len(asked), 110)
            self.assertEqual((done[0]["score_with"], done[0]["questions"]), (1.0, 55))
            self.assertIsNone(lab.bench.partial())
            self.assertIsNone(lab.bench.summary()["in_progress"])


class PassagesArmTests(unittest.TestCase):
    def test_questions_with_passages_are_also_asked_with_them(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            cases = {c["question"]: c for c in bench.make_cases(0)}
            asked, done = [], []

            def answer(text):
                asked.append(text)
                case = next(c for q, c in cases.items() if q in text)
                return json.dumps(perfect(case) if "Excerpts" not in text else {"answer": "-", "verdict": "insufficient evidence"})

            only_entanglement = lambda question: [{"ref": "P1", "text": "x"}] if "entangled" in question else []
            with patch.object(bench, "make_cases", lambda seed: list(cases.values())), \
                    patch.object(bench, "CALL_GAP_SECONDS", 0), patch.object(bench, "CHUNK_SIZE", 1000):
                lab.bench.start(answer, lambda: [], lambda r, p: done.append(r), timestamp(), only_entanglement)
                lab.bench.thread.join(timeout=300)
            with_passages = [text for text in asked if "Excerpts" in text]
            self.assertTrue(with_passages)
            self.assertEqual(len(asked), 2 * len(cases) + len(with_passages))
            self.assertEqual(done[0]["passages"]["questions"], len(with_passages))
            self.assertLess(done[0]["passages"]["with"], done[0]["passages"]["without"])   # Passages hurt here.
            self.assertEqual(done[0]["score_without"], 1.0)                                 # Other arms unaffected.


class IndependentTeacherTests(unittest.TestCase):
    def test_checker_is_from_another_family_than_the_writer(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            t = lab.teacher
            self.assertEqual(t.checker_for("openai/gpt-oss-120b"), teacher.INDEPENDENT_MODEL)
            self.assertEqual(t.checker_for("qwen-local"), teacher.DEFAULT_MODEL)   # The local Qwen is checked by gpt-oss.
            self.assertNotEqual(t.checker_for(t.model).split("/")[0], t.model.split("/")[0])


if __name__ == "__main__":
    unittest.main()

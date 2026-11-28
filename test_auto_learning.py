import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import learning
import research
from lab import Lab
from test_research import JOURNAL, QUIET

GOOD = {"grounded": True, "novel_lesson": True, "runnable": True, "followup_passed": None}


def review(lab, check, lesson, score):
    draft = {"note": "n", "lesson": lesson, "next_check": "x"}
    saved = lab.learning.save_review("now", {"id": check, "name": "gravity_clock"}, "focus", draft, [], score=score)
    return saved, lab._auto_learn(saved, score)


class AutoLessonTests(unittest.TestCase):
    def test_good_lessons_are_learned_and_capped_per_tool(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Offset.", {}, manual=True)
            lessons = ["Compare the measured offset with a zero height control first.",
                       "Report the gravity model and its validity range explicitly.",
                       "Check whether the sign flips when the height changes sign.",
                       "Quote uncertainties for clock frequency comparisons at each height."]
            for text in lessons:
                self.assertTrue(review(lab, check, text, GOOD)[1])
            active = [lesson["text"] for lesson in lab.learning.active_for("gravity_clock")]
            all_active = [row for row in lab.learning.recent_lessons() if row["active"]]
            self.assertEqual(len(all_active), learning.MAX_ACTIVE_LESSONS_PER_TOOL)
            self.assertNotIn(lessons[0], [row["text"] for row in all_active])  # The oldest was retired.
            self.assertIn(lessons[-1], active)

    def test_weak_or_duplicate_lessons_are_not_learned(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Offset.", {}, manual=True)
            self.assertFalse(review(lab, check, "Vague lesson about physics in general.", {**GOOD, "grounded": False})[1])
            self.assertTrue(review(lab, check, "Compare the measured offset with a zero height control first.", GOOD)[1])
            self.assertFalse(review(lab, check, "Compare the measured offset with a zero height control first!", GOOD)[1])

    def test_turning_off_and_self_pause(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            check = lab.record_cycle({"name": "gravity_clock", "status": "pass"}, "Offset.", {}, manual=True)
            self.assertEqual(lab.update_lesson({"action": "auto", "enabled": False})[0], 200)
            self.assertFalse(review(lab, check, "Compare the measured offset with a zero height control first.", GOOD)[1])
            lab.update_lesson({"action": "auto", "enabled": True})
            with patch.object(lab.learning, "experiment_summary", return_value={"lessons_hurt": True}):
                self.assertIn("Paused automatically", lab.auto_learning()["reason"])
                self.assertFalse(review(lab, check, "Report the gravity model and its validity range.", GOOD)[1])


class LabMemoryTests(unittest.TestCase):
    def test_memory_dedupes_and_stays_within_budget(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            store = lab.research
            self.assertIsNotNone(store.add_memory("advice", "State the metric signature before quoting intervals.", "t", "now"))
            self.assertIsNone(store.add_memory("advice", "State the metric signature before quoting any intervals.", "t", "now"))
            for index in range(30):
                store.add_memory("dead end", f"Idea number {index} about throat {index} metres was ruled out "
                                             f"by the quantum energy bound in check {index}." + " pad" * 40, "j", "now")
            active = [row for row in store.memories(100) if row["active"]]
            self.assertLessEqual(sum(len(row["text"]) for row in active), research.MEMORY_CHARS + research.MEMORY_ENTRY_CHARS)
            self.assertTrue(store.forget_memory(active[0]["id"]))

    def test_rules_are_kept_and_listed_first(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            store = lab.research
            rule = "Use hbar, never h, in idea_formula."
            self.assertIsNotNone(store.add_rule(rule, "operator", "now"))
            self.assertIsNone(store.add_rule(rule, "operator", "now"))
            for index in range(30):
                store.add_memory("dead end", f"Idea {index} about throat {index} m was ruled out." + " pad" * 40, "j", "now")
            self.assertEqual(store.rules(), [rule])
            self.assertEqual(store.memory_block()[0], f"rule: {rule}")
            self.assertEqual(lab.scout._context()["rules_to_follow"], [rule])

    def test_rules_outlast_background_when_the_prompt_is_trimmed(self):
        rule = "rule: Use hbar, never h, in idea_formula."
        context = {"lab_memory": [rule] + [f"advice: note {i} " + "x" * 200 for i in range(20)],
                   "reviewer_feedback": "y" * 9000, "new_proposals": [{"title": "z" * 300}] * 5}
        small, cloud = research.journal_prompt(context, 9500), research.cloud_journal_prompt(context)
        self.assertIn(rule, small)
        self.assertNotIn("y" * 9000, small)       # Too big to fit with the rules, so the feedback goes first.
        self.assertLessEqual(len(small.encode("utf-8")), 9500)
        self.assertIn(rule, cloud)
        self.assertIn("note 19", research.cloud_journal_prompt({**context, "reviewer_feedback": "short"}))

    def test_ruled_out_idea_becomes_a_dead_end_memory_used_next_time(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
            with patch("lab.read_health", return_value=QUIET), patch("lab.read_gpu_temperature", return_value=55), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", return_value=JOURNAL):
                lab._research_gpu_job()
            memories = [row for row in lab.research.memories() if row["kind"] == "dead end"]
            self.assertEqual(len(memories), 1)
            self.assertIn("Ruled out", memories[0]["text"])
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Another.", {}, manual=True)
            context = lab.research.journal_context("", lab.cycles)
            # Provenance: the dead end names the check that produced it and records that check's code version.
            self.assertTrue(any(item.startswith("dead end (ruled out by check #") for item in context["lab_memory"]))
            self.assertIn("lab_memory", research.journal_prompt(context))
            self.assertEqual(memories[0]["digest"], __import__("experiments").tool_digest(memories[0]["tool"]))

    def test_dead_ends_from_a_changed_check_are_retired(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            store = lab.research
            store.add_memory("dead end", "A 1 m throat cannot stay open. Ruled out: too short.", "j", "now",
                             tool="wormhole_qei", check_id=5, digest="old-version")
            store.add_memory("dead end", "Rocket at 0.5c exhaust. Ruled out: mass ratio too high.", "j", "now",
                             tool="relativistic_rocket", check_id=6, digest="current")
            retired = store.retire_stale_memories(lambda tool: "current")
            self.assertEqual(retired, 1)
            self.assertEqual([m["text"][:6] for m in store.memories() if m["active"]], ["Rocket"])

    def test_advice_is_labelled_unverified_and_can_be_rolled_back(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            store = lab.research
            store.add_memory("advice", "Always compare with the strongest Casimir data.", "teacher", "2026-01-02")
            self.assertEqual(store.memory_block(count_use=False), ["unverified advice: Always compare with the strongest Casimir data."])
            self.assertEqual(store.retire_advice_since("2026-01-01"), 1)
            self.assertEqual(store.memory_block(count_use=False), [])

    def test_teacher_advice_is_remembered_and_forget_works_through_the_api(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "groq-key.txt").write_text("gsk_" + "a" * 40, encoding="utf-8")
            with closing(Lab(Path(directory))) as lab:
                lab.research.save_entry("2026-01-01T00:00:00+00:00", json.loads(JOURNAL), {}, 1)
                verdict = {"verdict": "agree", "physics_errors": "none", "idea_assessment": "fine",
                           "advice": "Quote the throat radius in Planck lengths as well as metres."}
                with patch("teacher.call_groq", return_value=json.dumps(verdict)):
                    lab.teacher.step("now")
                memory = next(row for row in lab.research.memories() if row["kind"] == "advice")
                self.assertIn("Planck lengths", memory["text"])
                self.assertEqual(lab.update_lesson({"action": "forget", "id": memory["id"]})[0], 200)
                self.assertFalse(any(row["active"] for row in lab.research.memories()))
                self.assertIn("memory", lab.snapshot()["learning"])


if __name__ == "__main__":
    unittest.main()

import io
import json
import tempfile
import time
import unittest
from contextlib import closing
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import judge
import ladder
from lab import Lab
from test_ladder import PASSES, UNITS_OK, item
from test_research import QUIET
from test_scout import NEW, fake_groq

HOLDS = {"idea_holds": "yes", "idea_is_known": "possibly new"}
SEARCHED = {"idea_is_known": "possibly new", "closest_work": "none", "papers_searched": 3}


def reply(verdict, chunks=()):
    text = "Here is my verdict:\n```json\n" + json.dumps(verdict) + "\n```"
    return {"candidates": [{"content": {"parts": [{"text": text}]},
                            "groundingMetadata": {"groundingChunks": [{"web": {"uri": u, "title": t}} for u, t in chunks]}}]}


class ParseTests(unittest.TestCase):
    def test_reads_json_and_sources(self):
        verdict = judge.parse_reply(reply({"idea_holds": "no", "idea_is_known": "well known", "closest_work": "Ford 1996",
                                           "reason": "Already bounded."}, [("https://example.org/a", "Paper A"),
                                                                           ("javascript:alert(1)", "Bad")]))
        self.assertEqual((verdict["idea_holds"], verdict["idea_is_known"]), ("no", "well known"))
        self.assertEqual(verdict["sources"], [{"title": "Paper A", "url": "https://example.org/a"}])
        self.assertTrue(verdict["searched"])

    def test_incomplete_answer_is_rejected(self):
        with self.assertRaises(judge.JudgeError):
            judge.parse_reply(reply({"idea_holds": "maybe"}))
        with self.assertRaises(judge.JudgeError):
            judge.parse_reply({"candidates": []})


class LadderWithJudgeTests(unittest.TestCase):
    def setUp(self):
        self.entry = item(result={**PASSES, "formula": UNITS_OK})

    def test_both_reviewers_are_needed(self):
        pending = ladder.climb(self.entry, HOLDS, None, {"pending": True})
        self.assertEqual(pending["level"], 3)
        self.assertIn("Gemini judge", pending["status"])
        problem = ladder.climb(self.entry, HOLDS, None, {"idea_holds": "no", "idea_is_known": "possibly new", "reason": "Breaks ANEC."})
        self.assertEqual(problem["level"], 3)
        self.assertIn("Breaks ANEC", problem["status"])
        known = ladder.climb(self.entry, HOLDS, None, {"idea_holds": "yes", "idea_is_known": "probably known",
                                                         "closest_work": "Visser 1995"})
        self.assertEqual(known["level"], 4)
        self.assertIn("Visser 1995", known["status"])
        top = ladder.climb(self.entry, HOLDS, SEARCHED, {"idea_holds": "yes", "idea_is_known": "possibly new", "sources": []})
        self.assertEqual(top["level"], 5)
        self.assertEqual(top["judge"]["idea_is_known"], "possibly new")

    def test_without_a_judge_the_ladder_works_as_before(self):
        self.assertEqual(ladder.climb(self.entry, HOLDS, SEARCHED, None)["level"], 5)


class JudgeFlowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("lab.read_gpu_temperature", return_value=55))
        self.enterContext(patch("lab.read_health", return_value=QUIET))

    def make_lab(self, directory):
        (Path(directory) / "groq-key.txt").write_text("gsk_" + "a" * 40, encoding="utf-8")
        (Path(directory) / "gemini-key.txt").write_text("# comment\nAIza" + "b" * 35 + "\n", encoding="utf-8")
        lab = Lab(Path(directory))
        with patch("teacher.call_groq", side_effect=fake_groq(NEW)), patch("papers.search_arxiv", return_value=[]), \
                patch("papers.search_openalex", return_value=[]):
            lab._scout_step()
            lab.teacher.after = 0
            lab.teacher.step("now")
        return lab

    def opener(self, payload=None, error=None):
        mocked = patch("judge.build_opener").start()
        self.addCleanup(patch.stopall)
        if error:
            mocked.return_value.open.side_effect = error
        else:
            mocked.return_value.open.return_value = io.BytesIO(json.dumps(payload).encode())
        return mocked

    def test_scout_idea_waits_for_then_passes_the_judge(self):
        with tempfile.TemporaryDirectory() as directory, closing(self.make_lab(directory)) as lab:
            self.assertEqual(lab.ladders()[0]["level"], 3)
            opener = self.opener(reply({"idea_holds": "yes", "idea_is_known": "possibly new", "closest_work": "None found",
                                        "reason": "No mistake found."}, [("https://arxiv.org/abs/x", "Related")]))
            self.assertTrue(lab._judge_step())
            request = opener.return_value.open.call_args.args[0]
            self.assertIn("google_search", request.data.decode())
            self.assertEqual(request.headers["X-goog-api-key"], "AIza" + "b" * 35)
            position = lab.ladders()[0]
            self.assertEqual(position["level"], 5)
            self.assertEqual(position["judge"]["sources"][0]["title"], "Related")
            self.assertFalse(lab.judge.due())

    def test_rate_limit_backs_off(self):
        with tempfile.TemporaryDirectory() as directory, closing(self.make_lab(directory)) as lab:
            headers = Message()
            self.opener(error=HTTPError("https://x", 429, "Too Many", headers, io.BytesIO(b"{}")))
            lab._judge_step()
            self.assertGreater(lab.judge.after, time.time() + 30 * 60)
            self.assertEqual(lab.ladders()[0]["level"], 3)

    def test_off_without_key(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            self.assertFalse(lab.judge.enabled)
            self.assertIn("gemini-key.txt", lab.snapshot()["judge"]["status"])


if __name__ == "__main__":
    unittest.main()

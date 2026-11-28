import json
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import scout
from lab import Lab
from test_research import QUIET, WORMHOLE, store

IDEA = {"idea": "A probe orbiting a supermassive black hole at five horizon radii ages more slowly than Earth.",
        "rationale": "Gravitational time dilation grows near the horizon while tides stay gentle for a huge mass.",
        "formula": "tau = (3*hbar*G*b**2/(4*pi*c**7))**(1/4)",
        "derivation": "rho = c**4/(8*pi*G*b**2); tau = (3*hbar*G*b**2/(4*pi*c**7))**(1/4)", "limit": "b -> 0: tau = 0",
        "idea_check": "black_hole_time", "idea_value": 5,
        "idea_test": "Ruled out if the orbit is unstable or the tides are too strong.", "search_terms": "wormhole quantum inequality Planck throat"}
NEW = {"idea_is_known": "possibly new", "closest_work": "Ford and Roman 1996", "reason": "No exact match."}
KNOWN = {"idea_is_known": "well known", "closest_work": "Ford and Roman 1996, PRD 53, 5496", "reason": "This is their bound."}
HOLDS = {"verdict": "agree", "physics_errors": "none", "idea_assessment": "Consistent at Planck scale.",
         "advice": "Next, consider macroscopic throats.", "idea_holds": "yes", "idea_is_known": "possibly new"}


def lab_with_key(directory):
    (Path(directory) / "groq-key.txt").write_text("gsk_" + "a" * 40, encoding="utf-8")
    return Lab(Path(directory))


def fake_groq(novelty):
    def call(key, model, prompt, schema, name):
        return json.dumps({"scout_idea": IDEA, "novelty_check": novelty, "scout_check": HOLDS}[name])
    return call


class ScoutTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("lab.read_gpu_temperature", return_value=55))
        self.enterContext(patch("lab.read_health", return_value=QUIET))

    def run_scout(self, lab, novelty):
        with patch("teacher.call_groq", side_effect=fake_groq(novelty)), \
                patch("papers.search_arxiv", return_value=[{**WORMHOLE, "title": "Live arXiv wormhole paper"}]), \
                patch("papers.search_openalex", return_value=[]):
            lab._scout_step()
            lab.teacher.after = 0
            lab.teacher.step("now")
            lab._note_ladder()

    def test_scout_idea_is_checked_and_climbs_the_ladder(self):
        with tempfile.TemporaryDirectory() as directory, closing(lab_with_key(directory)) as lab:
            store(lab, WORMHOLE)
            self.run_scout(lab, NEW)
            idea = lab.scout.entries()[0]
            self.assertEqual(idea["idea_result"]["verdict"], "within reach")
            self.assertEqual(idea["idea_result"]["formula"]["verdict"], "units ok")
            self.assertTrue(any(paper["title"] == "Live arXiv wormhole paper" for paper in idea["related"]))
            position = next(row for row in lab.ladders() if row["source"] == "scout")
            self.assertEqual(position["level"], 5)
            self.assertTrue(list((Path(directory) / "worth-showing").glob("idea-scout-*.md")))
            self.assertFalse(lab.scout.due())  # Next idea in about six hours.

    def test_prior_work_search_stops_known_ideas_at_step_four(self):
        with tempfile.TemporaryDirectory() as directory, closing(lab_with_key(directory)) as lab:
            self.run_scout(lab, KNOWN)
            position = next(row for row in lab.ladders() if row["source"] == "scout")
            self.assertEqual(position["level"], 4)
            self.assertIn("Ford and Roman", position["status"])

    def test_groq_failure_backs_off_without_crashing(self):
        from teacher import TeacherError
        with tempfile.TemporaryDirectory() as directory, closing(lab_with_key(directory)) as lab:
            with patch("teacher.call_groq", side_effect=TeacherError("Groq could not be reached.")):
                lab._scout_step()
            self.assertGreater(lab.scout.after, time.time() + 60)
            self.assertEqual(lab.scout.entries(), [])
            self.assertIn("Scout paused", lab.snapshot()["scout"]["status"])

    def test_off_without_groq_keys(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            self.assertFalse(lab.scout.due())

    def test_bad_idea_is_rejected(self):
        with self.assertRaises(ValueError):
            scout.parse_idea(json.dumps({**IDEA, "idea_check": "time_machine"}))


if __name__ == "__main__":
    unittest.main()

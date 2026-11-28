import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import experiments
import ladder
import research
import scout
from lab import Lab, idea_verdict
from test_research import QUIET
from workflow import TOPICS, verify_case

FUTURE = ("time_jump_energy", "relativistic_rocket", "light_sail", "black_hole_time")


class FutureToolTests(unittest.TestCase):
    def test_future_topics_pass_their_references(self):
        for topic in (t for t in TOPICS if t.tool in FUTURE):
            for case in (topic.case, topic.control):
                with self.subTest(tool=topic.tool, case=case):
                    inputs = experiments.validate_experiment(topic.tool, case)
                    result = experiments.run_experiment(topic.tool, inputs)
                    self.assertEqual(result["status"], "pass", result)
                    self.assertTrue(verify_case(topic.tool, inputs, result)["passed"])

    def test_known_numbers(self):
        trip = experiments.run_experiment("time_jump_energy", {"speed_fraction": 0.99, "ship_mass_t": 1})["data"]
        self.assertAlmostEqual(trip["gamma"], 7.0888, places=3)
        self.assertAlmostEqual(trip["energy_j"] / 5.47e20, 1, places=2)
        photon = experiments.run_experiment("relativistic_rocket", {"speed_fraction": 0.9, "exhaust_fraction": 1})["data"]
        self.assertAlmostEqual(photon["mass_ratio_one_burn"], (1.9 / 0.1) ** 0.5, places=6)
        sail = experiments.run_experiment("light_sail", {"laser_power_gw": 100, "sail_mass_g": 1, "speed_fraction": 0.2})["data"]
        self.assertAlmostEqual(sail["time_to_speed_s"], 89.9, delta=0.5)
        self.assertFalse(sail["feasible"])
        hole = experiments.run_experiment("black_hole_time", {"bh_mass_solar": 4.3e6, "radius_rs": 3})["data"]
        self.assertAlmostEqual(hole["earth_years_per_ship_year"], 2 ** 0.5, places=6)
        self.assertTrue(hole["feasible"])

    def test_verdicts_and_ladder(self):
        self.assertEqual(idea_verdict("light_sail", {"feasible": False}), "beyond today")
        self.assertEqual(idea_verdict("black_hole_time", {"feasible": True}), "within reach")
        item = {"id": 1, "entry": {"idea": "A sail.", "idea_formula": "none"},
                "idea_result": {"tool": "light_sail", "status": "pass", "verdict": "beyond today", "summary": "68,000 g"}}
        position = ladder.climb(item, None)
        self.assertEqual(position["level"], 2)
        self.assertIn("beyond today's means", position["status"])


class TrackTests(unittest.TestCase):
    def test_scout_alternates_tracks(self):
        self.assertIn("proven", scout.idea_prompt({}, "future"))
        self.assertIn("relativistic_rocket", scout.idea_prompt({}, "future"))
        self.assertIn("single bit can be received before it was sent", scout.idea_prompt({}, "past"))
        self.assertIn("relativistic_rocket", research.IDEA_KNOBS)
        self.assertEqual(research.clean_query("antimatter rocket design"), "antimatter rocket design")

    def test_second_scout_idea_is_future_track(self):
        idea = {"idea": "Ride a laser sail.", "rationale": "r", "formula": "t = L/v", "idea_check": "light_sail",
                "idea_value": 100, "idea_test": "t", "search_terms": "laser light sail probe"}
        novelty = {"idea_is_known": "well known", "closest_work": "Lubin 2016", "reason": "Starshot."}
        prompts = []

        def call(key, model, prompt, schema, name, **_):
            prompts.append(prompt)
            return json.dumps(idea if name == "scout_idea" else novelty)

        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "groq-key.txt").write_text("gsk_" + "a" * 40, encoding="utf-8")
            with closing(Lab(Path(directory))) as lab, patch("teacher.call_groq", side_effect=call), \
                    patch("papers.search_arxiv", return_value=[]), patch("papers.search_openalex", return_value=[]), \
                    patch("lab.read_health", return_value=QUIET), \
                    patch("lab.read_gpu_temperature", return_value=55):
                lab._scout_step()
                lab.scout.after = 0
                lab._scout_step()
                tracks = [item["entry"]["track"] for item in lab.scout.entries()]
                self.assertEqual(sorted(tracks), ["future", "past"])
                future = next(item for item in lab.scout.entries() if item["entry"]["track"] == "future")
                self.assertEqual(future["idea_result"]["verdict"], "beyond today")
            self.assertTrue(any("proven" in prompt for prompt in prompts))


if __name__ == "__main__":
    unittest.main()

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
from lab import Lab
from test_research import JOURNAL, QUIET

LAW = "t*sqrt(1 - 2*G*M/(r*c**2) - v**2/c**2)"
# Clocks change with the 4th power of G*M/(r*c**2): tiny where clocks were measured, large near a horizon.
SURVIVOR = f"tau = {LAW}*(1 + k*(G*M/(r*c**2))**4)"
# Clocks change with the 8th power of the Lorentz factor: passed while the fastest clock was 0.338c ions,
# ruled out by muons at gamma 29.33.
SPEED_ONLY = "tau = t*sqrt(1-v**2/c**2)*(1+k*sqrt(1-v**2/c**2)**(-8))"


def check(formula):
    return experiments.run_new_physics_check(formula)["data"]


class NewPhysicsCheckTests(unittest.TestCase):
    def test_each_verdict(self):
        cases = [
            (f"tau = {LAW}*(1 + k*v**4/c**4)", "ruled out", "too little to matter"),
            (f"tau = {LAW}*(1 + k*v/c)", "ruled out", "too little to matter"),
            ("tau = t*(1 - v**2/(2*c**2)) + k*t", "ruled out", "does not give back any known clock law"),
            (f"tau = {LAW} + k*v", "ruled out", "different units"),
            (f"tau = {LAW}*(1 + k)*v", "ruled out", "but tau is a time"),
            ("tau = t*sqrt(1 - v**2/c**2) + k*t*(G*M/(r*c**2))**2", "not testable", "cannot test it"),
            (SURVIVOR, "passes", "testable prediction"),
        ]
        for formula, verdict, text in cases:
            with self.subTest(formula=formula):
                data = check(formula)
                self.assertEqual(data["verdict"], verdict, data)
                self.assertIn(text, data["summary"])

    def test_limit_comes_from_the_tightest_measurement(self):
        data = check(f"tau = {LAW}*(1 + k*v**2/c**2)")
        self.assertIn("Botermann", data["summary"])
        self.assertLess(data["k_max"], 1e-7)
        gravity = check(f"tau = {LAW}*(1 + k*G*M/(r*c**2))")
        self.assertIn("Galileo", gravity["summary"])
        self.assertTrue(all(row["doi"] for row in gravity["experiments"]))

    def test_muons_close_the_speed_loophole(self):
        data = check(SPEED_ONLY)
        self.assertEqual(data["verdict"], "ruled out")
        self.assertIn("Muons at gamma 29.33", data["summary"])
        self.assertTrue(any(row["doi"] == "10.1038/268301a0" for row in data["experiments"]))

    def test_survivor_makes_a_prediction_where_clocks_were_never_measured(self):
        data = check(SURVIVOR)
        self.assertIn("3 horizon radii", data["prediction"])
        self.assertIn("GRAVITY", data["summary"])
        self.assertNotIn("Caution", data["summary"])     # The target is not faster than measured clocks.

    def test_bad_input_never_reaches_the_parser(self):
        for formula in ("tau = __import__('os')", "E = k*M*c**2", "tau = t*sqrt(1 - v**2/c**2)", "tau = k*L"):
            with self.subTest(formula=formula):
                self.assertEqual(check(formula)["verdict"], "unreadable")


class NewPhysicsFlowTests(unittest.TestCase):
    def test_journal_takes_three_tracks_in_turn(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            tracks = []
            for _ in range(4):
                tracks.append(lab.research.journal_track())
                lab.research.save_entry("2026-01-01T00:00:00+00:00", json.loads(JOURNAL), {}, 0)
            self.assertEqual(tracks, ["past", "future", "past", "new physics"])   # The past track is primary.
            self.assertIn("track_this_hour", research.journal_prompt({"track_this_hour": "new physics"}))

    def test_new_physics_idea_climbs_to_step_three(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab, \
                patch("lab.read_gpu_temperature", return_value=55):
            lab.journal_cloud_retry_at = float("inf")  # Use the Qwen backup writer.
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
            entry = {**json.loads(JOURNAL), "idea_check": "new_physics", "idea_value": 0, "idea_formula": SURVIVOR}
            with patch("lab.read_health", return_value=QUIET), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", return_value=json.dumps(entry)):
                self.assertTrue(lab._research_gpu_job())
            saved = lab.research.last_entry()
            self.assertEqual(saved["idea_result"]["verdict"], "passes", saved["idea_result"])
            position = lab.ladders()[0]
            self.assertEqual((position["level"], position["track"]), (3, "new physics"), position)
            self.assertTrue(any(t["name"] == "new_physics_check" for t in lab.snapshot()["tests"]))

    def test_ruled_out_new_physics_is_remembered(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            saved = {"id": 1, "entry": {"idea": "Clocks slow more at high speed.", "idea_check": "new_physics",
                                        "idea_value": 0, "idea_formula": f"tau = {LAW}*(1 + k*v**4/c**4)"}}
            lab.research.save_entry("2026-01-01T00:00:00+00:00", {**json.loads(JOURNAL), **saved["entry"]}, {}, 0)
            outcome = lab._run_idea_check(saved)
            self.assertEqual(outcome["verdict"], "ruled out")
            self.assertEqual(ladder.climb({"id": 1, "entry": saved["entry"], "idea_result": outcome}, None)["level"], 2)
            self.assertTrue(any("Ruled out" in item["text"] for item in lab.research.memories()))

    def test_each_entry_revises_the_last_idea_on_its_own_track(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab:
            store = lab.research
            for track, idea, tool in (("past", "Past idea.", "wormhole_qei"), ("future", "Future idea.", "light_sail")):
                store.save_entry("2026-01-01T00:00:00+00:00", {**json.loads(JOURNAL), "idea": idea, "idea_check": tool},
                                 {"track_this_hour": track}, 0)
            store.attach_idea_result(1, {"status": "pass", "verdict": "ruled out", "summary": "Throat too wide."})
            store.attach_idea_result(2, {"status": "pass", "verdict": "beyond today", "summary": "Sail too fast."})
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
            context = store.journal_context("2000-01-01T00:00:00+00:00", 1)
            self.assertEqual(context["track_this_hour"], "past")
            self.assertEqual((context["previous_idea"], context["previous_idea_entry"]), ("Past idea.", 1))
            self.assertEqual(context["previous_idea_check"], "Throat too wide.")
            # The two directions share findings: the past entry sees the future track's latest result.
            self.assertEqual([f["idea"] for f in context["findings_from_other_tracks"]], ["Future idea."])
            self.assertIn("revise: your idea and formula this hour are the corrected version",
                          research.journal_prompt(context))
            # Older entries without a stored track are placed by the calculation they chose.
            self.assertEqual(research.entry_track({"entry": {"idea_check": "light_sail"}, "context": {}}), "future")
            self.assertEqual(research.entry_track({"entry": {"idea_check": "new_physics_past"}, "context": {}}), "new physics")

    def test_scout_has_a_new_physics_prompt(self):
        prompt = scout.idea_prompt({}, "new physics")
        self.assertIn(research.KNOWN_CLOCK_LAW, prompt)
        self.assertIn("new_physics", json.dumps(scout.IDEA_SCHEMA))


CASIMIR = "-pi**2*hbar*c/(720*a**4)"
# Extra negative energy growing as (Planck length / gap)^12: invisible at 0.1 micrometre, huge at one atom.
PAST_SURVIVOR = f"rho = {CASIMIR}*(1 + k*(G*hbar/c**3)**6/a**12)"


def past_check(formula):
    return experiments.run_negative_energy_check(formula)["data"]


class NegativeEnergyCheckTests(unittest.TestCase):
    def test_each_verdict(self):
        cases = [
            (f"rho = {CASIMIR}*(1 + k)", "ruled out", "a person needs about 1 m"),
            (f"rho = {CASIMIR}*(1 + k*G*hbar/(c**3*a**2))", "ruled out", "a person needs about 1 m"),
            ("rho = -hbar*c/a**4*(1 + k)", "ruled out", "does not give back the Casimir law"),
            (f"rho = {CASIMIR} + k*a", "ruled out", "different units"),
            (f"rho = {CASIMIR}*(1 + k**2*G*hbar/(c**3*a**2))", "not testable", "cannot test it"),
            (PAST_SURVIVOR, "passes", "testable prediction"),
        ]
        for formula, verdict, text in cases:
            with self.subTest(formula=formula):
                data = past_check(formula)
                self.assertEqual(data["verdict"], verdict, data)
                self.assertIn(text, data["summary"])

    def test_limit_and_cautions(self):
        data = past_check(f"rho = {CASIMIR}*(1 + k)")
        self.assertAlmostEqual(data["k_max"], 0.02)          # Twice Mohideen & Roy's 1%.
        self.assertIn("Mohideen", data["summary"])
        self.assertGreater(data["known_smallest_throat_m"], 1e14)
        survivor = past_check(PAST_SURVIVOR)
        self.assertIsNone(survivor["k_max"])                  # Beyond the float range; kept as text.
        self.assertIn("e331", survivor["k_max_text"])
        self.assertLess(survivor["smallest_throat_m"], 1)
        self.assertIn("0.1 micrometres", survivor["summary"])
        self.assertIn("quantum energy inequalities", survivor["summary"])
        self.assertTrue(all(row["doi"] for row in survivor["experiments"]))

    def test_bad_input_never_reaches_the_parser(self):
        for formula in ("rho = __import__('os')", f"tau = {CASIMIR}*k", f"rho = {CASIMIR}", f"rho = {CASIMIR}*(1+k*M)"):
            with self.subTest(formula=formula):
                self.assertEqual(past_check(formula)["verdict"], "unreadable")

    def test_new_physics_turns_alternate_direction(self):
        self.assertEqual([research.new_physics_tool(n) for n in (3, 7, 11, 15)],
                         [research.NEW_PHYSICS, research.NEW_PHYSICS_PAST] * 2)
        prompt = scout.idea_prompt({}, "new physics", research.NEW_PHYSICS_PAST)
        self.assertIn(research.KNOWN_CASIMIR_LAW, prompt)
        self.assertIn("new_physics_past", json.dumps(scout.IDEA_SCHEMA))
        self.assertIn("new_physics_past", research.journal_prompt({}))

    def test_past_idea_climbs_to_step_three(self):
        with tempfile.TemporaryDirectory() as directory, closing(Lab(Path(directory))) as lab, \
                patch("lab.read_gpu_temperature", return_value=55):
            lab.journal_cloud_retry_at = float("inf")
            lab.record_cycle({"name": "causality_check", "status": "pass"}, "Interval.", {}, manual=True)
            entry = {**json.loads(JOURNAL), "idea_check": "new_physics_past", "idea_value": 0,
                     "idea_formula": PAST_SURVIVOR}
            with patch("lab.read_health", return_value=QUIET), \
                    patch("learning.model_status", return_value={"available": True}), \
                    patch("research.run_model", return_value=json.dumps(entry)):
                self.assertTrue(lab._research_gpu_job())
            saved = lab.research.last_entry()
            self.assertEqual(saved["idea_result"]["verdict"], "passes", saved["idea_result"])
            self.assertEqual(saved["idea_result"]["tool"], "new_physics_past")
            position = lab.ladders()[0]
            self.assertEqual((position["level"], position["track"]), (3, "new physics"), position)
            self.assertTrue(any(t["name"] == "negative_energy_check" for t in lab.snapshot()["tests"]))


if __name__ == "__main__":
    unittest.main()

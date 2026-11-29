"""The idea's text and its calculation must describe the same case. Cases are taken from real journal entries."""
import unittest

import consistency
import precheck


def entry(idea, check, value):
    return {"idea": idea, "idea_check": check, "idea_value": value, "idea_formula": "none"}


class StatedInputTests(unittest.TestCase):
    def test_numbers_are_read_in_the_calculators_units(self):
        cases = (
            ("throat_radius_m", "a throat of radius 6×10⁻³⁶ m", 6e-36),
            ("throat_radius_m", "sustain a 1 µm wormhole throat", 1e-6),
            ("throat_radius_m", "radius ~1e-35 m", 1e-35),
            ("radius_rs", "orbit at 1.5 horizon radii", 1.5),
            ("radius_rs", "orbit at r = 4 GM/c²", 2.0),
            ("exhaust_fraction", "a photon-drive (exhaust at c)", 1.0),
            ("exhaust_fraction", "exhaust velocity is 0.9 c", 0.9),
            ("laser_power_gw", "a 10 TW laser", 10_000.0),
            ("rotation_deg", "a full 2π rotation each loop", 360.0),
            ("rotation_deg", "a 180° rotation", 180.0),
            ("spin", "spin parameter x=0.99", 0.99),
            ("string_tension", "dimensionless tension x=0.05", 0.05),
            ("speed_fraction", "to 0.99 c", 0.99),
        )
        for knob, text, expected in cases:
            with self.subTest(text=text):
                values = [value for value, _ in consistency.stated_inputs(knob, text)]
                self.assertTrue(any(abs(v - expected) <= 1e-9 * max(1, abs(expected)) for v in values), values)

    def test_speeds_and_units_that_are_not_the_input_are_ignored(self):
        self.assertEqual(consistency.stated_inputs("throat_radius_m", "moving at 3 m/s for 5 min"), [])
        self.assertEqual(consistency.stated_inputs("exhaust_fraction", "accelerate a probe to 0.9 c"), [])


class MismatchTests(unittest.TestCase):
    def test_the_real_mismatches_are_caught(self):
        rotation = consistency.mismatches(entry("A closed timelike curve where a qubit experiences a full 2π rotation "
                                                "each loop.", "ctc_qubit", 180))
        self.assertIn("change idea_value to 360", rotation[0])
        radius = consistency.mismatches(entry("Send a crewed probe to orbit a supermassive black hole at r = 4 GM/c².",
                                              "black_hole_time", 4))
        self.assertIn("2 horizon radii", radius[0])
        slowdown = consistency.mismatches(entry("Place a probe at 4 R_s around a black hole to achieve a proper-time "
                                                "slowdown of ≈2.5×.", "black_hole_time", 4))
        self.assertIn("gives 1.26", slowdown[0])
        rocket = consistency.mismatches(entry("A photon-drive (exhaust at c) to 0.99 c, achieving a time-dilation "
                                              "factor ≈7.", "relativistic_rocket", 1))
        self.assertIn("2.29", rocket[0])                # The calculator tests a 0.9c trip, not 0.99c.

    def test_ideas_that_agree_with_their_calculation_pass(self):
        for idea, check, value in (
            ("A staged antimatter-fusion drive with exhaust speed 0.3 c, giving a ~5 yr ship-time jump (~11 yr "
             "Earth time).", "relativistic_rocket", 0.3),
            ("Use a ground-based 100 GW laser to push a 1 g sail to 0.2 c.", "light_sail", 100),
            ("Place a probe at 4 R_s, where each year on board is about 1.26 years far away.", "black_hole_time", 4),
            ("A transient wormhole of radius 6×10⁻³⁶ m.", "wormhole_qei", 6e-36),
            ("A Lloyd-type loop with a 180° qubit rotation.", "no_signal_qubit", 180),
            ("Spin a superconducting torus to make a closed timelike curve.", "ctc_qubit", 360),   # No number stated.
        ):
            with self.subTest(idea=idea):
                self.assertEqual(consistency.mismatches(entry(idea, check, value)), [])

    def test_formulas_written_in_the_text_are_checked(self):
        wrong = {**entry("A throat.", "wormhole_qei", 1e-33, ),
                 "learned": "The density needed is rho = -c**2/(8*pi*G*b**2), far beyond Casimir plates."}
        found = precheck.prose_formula_problems(wrong)
        self.assertEqual(len(found), 1)
        self.assertIn("In learned", found[0])
        self.assertIn("kg m^-3", found[0])                       # The units check says what is wrong.
        right = {**wrong, "learned": "The QEI bound |ρ| ≲ 3*ħ/(32*π²*c³*τ⁴) holds; the throat is 1e-33 m."}
        self.assertEqual(precheck.prose_formula_problems(right), [])   # Maths notation is read and passes.
        unreadable = {**wrong, "learned": "rho = -pi**2 hbar c/(720 a**4) and b = 1e-32 m."}
        self.assertEqual(precheck.prose_formula_problems(unreadable), [])   # Skipped, never guessed.
        factor = {**wrong, "learned": "Casimir plates give rho = -pi**2*hbar*c/(240*a**4) at a 1 nm gap."}
        self.assertIn("wrong size", precheck.prose_formula_problems(factor)[0])

    def test_the_quick_checks_send_a_mismatch_back(self):
        found = precheck.problems(entry("A qubit rotated by a full 2π rotation per loop.", "ctc_qubit", 180))
        self.assertTrue(any("2π rotation" in problem for problem in found))


if __name__ == "__main__":
    unittest.main()

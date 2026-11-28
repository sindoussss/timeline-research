"""Does the idea's text describe the case the lab actually calculates?

Two mistakes kept slipping through: the text names one input and idea_value holds another (entry #22 spoke of a
full 2*pi rotation but tested 180 degrees; entry #23 wrote r = 4 GM/c^2, which is 2 horizon radii, and tested 4),
and the text claims a result the lab's own calculation does not give (entry #34 claimed a 2.5x slowdown at four
horizon radii, where the calculator gives 1.26x). Both make the idea and its check disagree, so whatever the
check says is about a different idea.

This module reads the numbers an idea states in the units of its calculator's input, and the time-dilation
factor it claims, and compares them with idea_value and with the calculator's result. It only flags a mismatch
when the text states a value of the right kind and none of the stated values agrees; an idea that names no such
number is left alone.
"""
import math
import re
from functools import lru_cache

import experiments
import research

TOLERANCE = 0.05            # A stated input within 5% of idea_value counts as the same.
FACTOR_TOLERANCE = 0.15     # A claimed dilation factor within 15% of the calculated one counts as the same.
DILATION_TOOLS = ("time_jump_energy", "relativistic_rocket", "light_sail", "black_hole_time")

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-", "×": "x", "·": "*",
                         "∼": "~", "≃": "≈", "≅": "≈"})


def _num(name):
    """A number in any of the forms the writers use: 6x10^-36, 6e-36, 10^-36, 0.99."""
    return (rf"(?<![\w.])(?:(?P<{name}a>\d+(?:\.\d+)?)\s*[x*]\s*10\s*(?:\^|\*\*)\s*(?P<{name}b>[-+]?\d+)"
            rf"|(?P<{name}c>\d+(?:\.\d+)?)[eE](?P<{name}d>[-+]?\d+)"
            rf"|10\s*(?:\^|\*\*)\s*(?P<{name}e>[-+]?\d+)"
            rf"|(?P<{name}f>\d+(?:\.\d+)?))")


def _value(match, name):
    group = match.groupdict()
    if group.get(f"{name}a") is not None:
        return float(group[f"{name}a"]) * 10 ** int(group[f"{name}b"])
    if group.get(f"{name}c") is not None:
        return float(group[f"{name}c"]) * 10 ** int(group[f"{name}d"])
    if group.get(f"{name}e") is not None:
        return 10.0 ** int(group[f"{name}e"])
    return float(group[f"{name}f"])


def normalise(text):
    text = str(text).translate(_DASHES)
    text = re.sub(r"10\s*([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "10^" + m.group(1).translate(_SUPERSCRIPTS), text)
    return text


N = _num("n")
LENGTH_UNITS = {"km": 1e3, "m": 1.0, "cm": 1e-2, "mm": 1e-3, "µm": 1e-6, "μm": 1e-6, "um": 1e-6, "nm": 1e-9, "fm": 1e-15}
POWER_UNITS = {"tw": 1e3, "gw": 1.0, "mw": 1e-3, "kw": 1e-6}

# For each calculator input: (pattern, how to turn a match into the input's units, how to describe it).
_PATTERNS = {
    "throat_radius_m": [(rf"{N}\s*(?P<u>km|cm|mm|µm|μm|um|nm|fm|m)(?![\w/²^*])",
                         lambda v, m: v * LENGTH_UNITS[m.group("u")], "m")],
    "speed_fraction": [(rf"{N}\s*c\b", lambda v, m: v, "c"),
                       (rf"{N}\s*%\s*of\s*(?:the\s*)?(?:speed\s*of\s*)?light", lambda v, m: v / 100, "c")],
    "bubble_speed_c": [(rf"{N}\s*c\b", lambda v, m: v, "c")],
    "mouth_speed_c": [(rf"{N}\s*c\b", lambda v, m: v, "c")],
    "exhaust_fraction": [(rf"exhaust[\w\s-]{{0,25}}?(?:at|of|=|≈|~|is|:)?\s*(?:{N}\s*)?c\b",
                          lambda v, m: v, "c")],
    "laser_power_gw": [(rf"{N}\s*(?P<u>tw|gw|mw|kw)\b", lambda v, m: v * POWER_UNITS[m.group("u").lower()], "GW")],
    "radius_rs": [(rf"{N}\s*(?:r_?s\b|rₛ|r_h\b|(?:event[- ])?horizon radi(?:i|us)|schwarzschild radi(?:i|us))",
                   lambda v, m: v, "horizon radii"),
                  (rf"{N}\s*G\s*\*?\s*M\s*/\s*\(?\s*c\s*(?:²|\^\s*2|\*\*\s*2)",
                   lambda v, m: v / 2, "GM/c²")],
    "rotation_deg": [(rf"{N}\s*(?:°|deg\b|degrees?)", lambda v, m: v, "°"),
                     (r"(?<![\w.])(?P<pi>\d+(?:\.\d+)?)?\s*(?:π|pi\b)\s*(?:-|\s)?(?:rad|rotation|turn|phase)",
                      lambda v, m: float(m.group("pi") or 1) * 180, "π")],
    "string_tension": [(rf"(?:tension|Gμ/c²|G\s*\*?\s*mu)[^.;]{{0,30}}?(?:=|of|≈|~)\s*{N}", lambda v, m: v, "")],
    "spin": [(rf"(?:spin(?:\s*parameter)?|a\*|a_\*)[^.;]{{0,20}}?(?:=|of|≈|~)?\s*{N}", lambda v, m: v, "")],
}
_PATTERNS["angle_deg"] = _PATTERNS["rotation_deg"]
FREQUENCY_UNITS = {"hz": 1.0, "mhz": 1e-3, "µhz": 1e-6, "μhz": 1e-6, "uhz": 1e-6, "nhz": 1e-9, "khz": 1e3}
_PATTERNS["nonlinearity_hz"] = [(rf"{N}\s*(?P<u>khz|mhz|µhz|μhz|uhz|nhz|hz)\b",
                                 lambda v, m: v * FREQUENCY_UNITS[m.group("u").lower()] if m.group("u") != "mHz"
                                 else v * 1e-3, "Hz")]
_PATTERNS["sorkin_kappa"] = [(rf"(?:κ|kappa)\s*(?:of\s*|[≈~=<]\s*)+{N}", lambda v, m: v, "")]


def stated_inputs(knob, text):
    """[(value in the input's units, as written)] for every number the text states for this input."""
    found = []
    text = normalise(text)
    for pattern, convert, unit in _PATTERNS.get(knob, []):
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if unit == "π":
                value = convert(None, match)
            elif all(match.group(f"n{k}") is None for k in "acef"):
                value = convert(1.0, match)            # "exhaust at c": a speed of exactly c.
            else:
                value = convert(_value(match, "n"), match)
            if math.isfinite(value):
                found.append((value, " ".join(match.group(0).split())))
    return found


def _agrees(a, b, knob):
    if knob in ("rotation_deg", "angle_deg"):
        a, b = a % 360, b % 360
        return min(abs(a - b), 360 - abs(a - b)) <= 1
    if a == b:
        return True
    return a != 0 and b != 0 and abs(a - b) / max(abs(a), abs(b)) <= TOLERANCE


A, B = _num("a"), _num("b")
_FACTOR_PATTERNS = (
    (rf"(?:dilation|slowdown|slow-down)(?:\s*factor)?\s*(?:of\s*)?(?:about\s*|roughly\s*|[≈~=]\s*)*{A}", None),
    (rf"{A}\s*(?:x|-?fold)\s*(?:[\w-]+\s*){{0,2}}?(?:slow|dilat|earth[- ]time|proper[- ]time|time|future|clock)", None),
    (rf"(?:γ|gamma|lorentz factor)\s*(?:of\s*)?(?:[≈~=]\s*)+{A}", None),
    (rf"{A}\s*(?:earth\s*)?years?\s*(?:into\s*the\s*future\s*)?per\s*(?:[\w-]+\s*)?year", None),
    (rf"{A}\s*-?\s*(?:yr|years?)\s*(?:[\w-]+\s*){{0,2}}?(?:ship|onboard|on board|aboard|on-board|proper)[^.;]{{0,60}}?"
     rf"{B}\s*(?:yr|years?)\s*(?:[\w-]+\s*){{0,1}}?(?:earth|external|far|outside|home)", "ratio"),
)


def claimed_factors(text):
    """[(factor, as written)] for every time-dilation factor above 1 the text claims."""
    text = normalise(text)
    found = []
    for pattern, kind in _FACTOR_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            factor = _value(match, "b") / _value(match, "a") if kind == "ratio" and _value(match, "a") else \
                _value(match, "a")
            if math.isfinite(factor) and factor > 1.001:
                found.append((factor, " ".join(match.group(0).split())))
    return found


@lru_cache(maxsize=256)
def _calculated_factor(tool, knob, value):
    data = experiments.run_experiment(tool, {knob: value}).get("data") or {}
    factor = data.get("earth_years_per_ship_year")
    return factor if isinstance(factor, (int, float)) and math.isfinite(factor) and factor > 0 else None


def _fmt(value):
    return f"{value:.3g}" if 1e-3 <= abs(value) < 1e4 else f"{value:.2e}"


def mismatches(entry):
    """Sentences for precheck when the idea's text and its calculation disagree. Empty when they agree."""
    tool, value, idea = entry.get("idea_check"), entry.get("idea_value"), str(entry.get("idea", ""))
    knob = research.IDEA_KNOBS.get(tool)
    if not knob or type(value) not in (int, float) or research.isnone(idea):
        return []
    field = experiments._TOOLS[tool][3][knob]
    if not field["min"] <= value <= field["max"]:
        return []                              # The range check already reports this.
    found = []
    stated = stated_inputs(knob, idea)
    if stated and not any(_agrees(v, value, knob) for v, _ in stated):
        shown, written = stated[0]
        conversion = (" (one horizon radius is 2GM/c², so this is "
                      f"{_fmt(shown)} horizon radii)") if "GM" in written else ""
        found.append(f"The idea says \"{written}\"{conversion}, but idea_value is {_fmt(value)} {field['unit']}, so "
                     f"{tool} would test a different case from the one the idea describes. Make them agree: change "
                     f"idea_value to {_fmt(shown)} if the text is right, or correct the text.")
    if tool in DILATION_TOOLS:
        actual = _calculated_factor(tool, knob, float(value))
        claims = claimed_factors(idea)
        if actual and claims and not any(abs(c / actual - 1) <= FACTOR_TOLERANCE for c, _ in claims):
            claim, written = claims[0]
            found.append(f"The idea claims a time-dilation factor of about {_fmt(claim)} (\"{written}\"), but {tool} "
                         f"with idea_value {_fmt(value)} gives {_fmt(actual)} Earth years per ship year. Correct the "
                         "number in the idea, or if the idea needs a case the calculator does not test (for example "
                         "a different speed or mass), say so plainly in the idea instead of claiming the number.")
    return found

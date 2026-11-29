"""Research topics and reproducible controls chosen by the lab director."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    query: str
    search: str
    tool: str
    prediction: str
    case: dict
    control: dict


TOPICS = (
    Topic("gravitational redshift optical clock differential proper time",
          "gravitational redshift optical clocks", "gravity_clock",
          "Near Earth's surface the offset changes sign when the height difference changes sign.",
          {"height_m": 10}, {"height_m": -10}),
    Topic("traversable wormholes closed timelike curves chronology protection",
          "traversable wormholes", "causality_check",
          "The flat-spacetime control is null at the light-arrival boundary and spacelike just before it.",
          {"margin_s": 0}, {"margin_s": -0.25}),
    Topic("quantum retrocausality no-signalling theorem backward information transfer",
          "quantum retrocausality", "causality_check",
          "The flat-spacetime control is null at the light-arrival boundary and spacelike just before it.",
          {"margin_s": 0}, {"margin_s": -0.25}),
    Topic("postselected closed timelike curves Lloyd quantum information",
          "postselected closed timelike curves", "causality_check",
          "The flat-spacetime control is timelike after the light-arrival boundary and spacelike just before it.",
          {"margin_s": 0.25}, {"margin_s": -0.25}),
    Topic("wormhole time machine chronology protection quantum gravity topology",
          "wormhole time machine", "causality_check",
          "The flat-spacetime control is null at the light-arrival boundary and spacelike just before it.",
          {"margin_s": 0}, {"margin_s": -0.25}),
    Topic("wormhole stability semiclassical backreaction quantum energy inequalities",
          "wormhole backreaction", "causality_check",
          "The flat-spacetime control is timelike after the light-arrival boundary and spacelike just before it.",
          {"margin_s": 0.25}, {"margin_s": -0.25}),
    Topic("relativistic time dilation optical clock experiment proper time velocity",
          "relativistic time dilation clocks", "velocity_clock",
          "The clock lags at constant nonzero speed and agrees with the reference clock at rest.",
          {"speed_fraction": 0.6, "duration_s": 20}, {"speed_fraction": 0, "duration_s": 20}),
    Topic("special relativity proper time round trip twin paradox",
          "twin paradox proper time", "round_trip_clock",
          "At either selected speed, more time elapses on the home clock after reunion.",
          {"distance_ly": 4, "speed_fraction": 0.8}, {"distance_ly": 3, "speed_fraction": 0.6}),
    Topic("satellite atomic clocks orbital time dilation gravitational redshift GPS",
          "satellite clocks relativistic GPS", "orbit_clock",
          "A GPS-like clock gains time. The offset vanishes at the cancellation radius in this model.",
          {"altitude_km": 20_200}, {"altitude_km": 3_185.5}),
    Topic("relativistic time dilation proper time constant velocity clock lag",
          "proper time clock lag", "target_clock_offset",
          "A numerical speed solution agrees with the closed-form result, including at zero lag.",
          {"target_lag_s": 4, "duration_s": 20}, {"target_lag_s": 0, "duration_s": 20}),
    Topic("eccentric satellite orbit relativistic proper time clock offset",
          "eccentric orbit satellite clocks", "eccentric_orbit_clock",
          "Over a full orbit, the integrated clock offset agrees with the weak-field orbit average.",
          {"perigee_km": 400, "apogee_km": 12_000}, {"perigee_km": 20_200, "apogee_km": 20_200}),
    Topic("traversable wormhole quantum energy inequality throat size Ford Roman",
          "wormhole quantum inequality", "wormhole_qei",
          "A metre-wide throat violates the quantum energy bound; only a throat below about 1e-31 m can pass, and only "
          "for a short sampling time.",
          {"throat_radius_m": 1}, {"throat_radius_m": 1e-36}),
    Topic("Casimir effect negative energy traversable wormhole exotic matter",
          "Casimir wormhole", "casimir_throat",
          "Casimir plates for a metre-wide throat would need a gap far smaller than an atom; very large throats need less.",
          {"throat_radius_m": 1}, {"throat_radius_m": 1e16}),
    Topic("Deutsch closed timelike curves quantum consistency grandfather paradox",
          "Deutsch CTC consistency", "ctc_qubit",
          "A bit-flip loop has no consistent classical history but has a consistent quantum (Deutsch) state.",
          {"rotation_deg": 180}, {"rotation_deg": 0}),
    Topic("relativistic spacecraft energy requirements time dilation interstellar travel",
          "relativistic spacecraft energy", "time_jump_energy",
          "A one-tonne ship at 0.99c gains about 7 Earth years per ship year but needs far more energy than the world uses.",
          {"speed_fraction": 0.99, "ship_mass_t": 1}, {"speed_fraction": 0.1, "ship_mass_t": 1}),
    Topic("antimatter fusion propulsion relativistic rocket equation interstellar",
          "relativistic rocket propulsion", "relativistic_rocket",
          "Fusion-speed exhaust cannot make a near-light-speed round trip; faster exhaust lowers the fuel needed enormously.",
          {"speed_fraction": 0.9, "exhaust_fraction": 0.1}, {"speed_fraction": 0.9, "exhaust_fraction": 1}),
    Topic("laser driven light sail Breakthrough Starshot interstellar probe",
          "laser light sail", "light_sail",
          "A 100 GW laser can push a gram-scale probe to 0.2c in minutes, at accelerations no person survives.",
          {"laser_power_gw": 100, "sail_mass_g": 1, "speed_fraction": 0.2},
          {"laser_power_gw": 100, "sail_mass_g": 1e6, "speed_fraction": 0.01}),
    Topic("black hole orbit gravitational time dilation tidal forces supermassive",
          "black hole time dilation", "black_hole_time",
          "Near a supermassive black hole a person survives the tides; near a stellar one they do not.",
          {"bh_mass_solar": 4.3e6, "radius_rs": 3}, {"bh_mass_solar": 10, "radius_rs": 3}),
    Topic("Alcubierre warp drive quantum inequality bubble wall energy",
          "warp drive quantum inequalities", "warp_wall_qei",
          "Quantum inequalities force the bubble wall far below a proton radius at any plausible speed.",
          {"bubble_speed_c": 1}, {"bubble_speed_c": 10}),
)


# Separate closed-form references for the time-travel feasibility tools (plain floats, no SymPy).
_HBAR, _G, _C = 1.054_571_817e-34, 6.674_30e-11, 299_792_458
_PLANCK = math.sqrt(_HBAR * _G / _C**3)
IDEA_REFERENCES = {
    "wormhole_qei": lambda i: ("ratio", _C / i["throat_radius_m"] * (3 * _HBAR * _G * i["throat_radius_m"]**2
                                                                     / (4 * math.pi * _C**7)) ** 0.25,
                               "Light-crossing ratio, closed form (log10)"),
    "casimir_throat": lambda i: ("plate_gap_m", (math.pi**3 * _HBAR * _G * i["throat_radius_m"]**2 / (90 * _C**3)) ** 0.25,
                                 "Casimir plate gap, closed form (log10 m)"),
    "ctc_qubit": lambda i: ("classical_consistent", i["rotation_deg"] % 360 == 0,
                            "Classical consistency only for whole turns"),
    "warp_wall_qei": lambda i: ("max_wall_m", 100 * i["bubble_speed_c"] * _PLANCK, "Wall bound 100·v·l_P (log10 m)"),
    "time_jump_energy": lambda i: ("energy_j", (1 / math.sqrt(1 - i["speed_fraction"]**2) - 1) * i["ship_mass_t"] * 1000 * _C**2,
                                   "Kinetic energy (γ−1)mc², closed form (log10 J)"),
    "relativistic_rocket": lambda i: ("mass_ratio_one_burn",
                                      ((1 + i["speed_fraction"]) / (1 - i["speed_fraction"])) ** (1 / (2 * i["exhaust_fraction"])),
                                      "Relativistic rocket mass ratio, closed form (log10)"),
    "light_sail": lambda i: ("acceleration_m_s2", 2 * i["laser_power_gw"] * 1e9 / (i["sail_mass_g"] / 1000 * _C),
                             "Sail acceleration 2P/(mc), closed form (log10 m/s²)"),
    "black_hole_time": lambda i: ("earth_years_per_ship_year", 1 / math.sqrt(1 - 1.5 / i["radius_rs"]),
                                  "Orbit time dilation 1/sqrt(1 − 3/(2x)), closed form (log10)"),
    "wormhole_bit": lambda i: ("qei_ratio", _C / i["throat_radius_m"] * (3 * _HBAR * _G * i["throat_radius_m"]**2
                                                                         / (4 * math.pi * _C**7)) ** 0.25,
                               "Light-crossing ratio, closed form (log10)"),
    "gott_strings": lambda i: ("lorentz_factor_needed", 1 / math.sin(4 * math.pi * i["string_tension"]),
                               "Gott threshold 1/sin(4πGμ/c²), closed form (log10)"),
    "nonlinear_qm": lambda i: ("time_for_one_radian_s", 1 / (2 * math.pi * i["nonlinearity_hz"]),
                               "One radian of nonlinear phase 1/(2πf), closed form (log10 s)"),
    "born_rule": lambda i: ("runs_per_bit", 1 / i["sorkin_kappa"] ** 2, "Runs per bit 1/κ², closed form (log10)"),
}


def followup_cases(tool, inputs):
    """Offer only prevalidated cases that differ from the saved input."""
    if not inputs:
        return {}
    from experiments import validate_experiment

    try:
        saved = validate_experiment(tool, inputs)
    except ValueError:
        return {}
    choices = []
    for topic in TOPICS:
        if topic.tool != tool:
            continue
        for case in (topic.control, topic.case):
            candidate = validate_experiment(tool, case)
            if candidate != saved and candidate not in choices:
                choices.append(candidate)
    return {chr(65 + index): args for index, args in enumerate(choices)}


def verify_case(tool, inputs, result):
    """Compare the recorded result against a reference for the chosen inputs."""
    if result["status"] != "pass":
        return {"passed": False, "summary": "The sandbox did not pass the calculation."}
    data = result.get("data", {})
    if tool == "target_clock_offset":
        fraction = inputs["target_lag_s"] / inputs["duration_s"]
        measured, expected, tolerance = data["speed_fraction"], math.sqrt(fraction * (2 - fraction)), 1e-9
        name = "Closed-form speed (fraction of c)"
    elif tool in IDEA_REFERENCES:
        key, expected_value, name = IDEA_REFERENCES[tool](inputs)
        raw = data[key]
        if isinstance(expected_value, bool):
            measured, expected, tolerance = float(bool(raw)), float(expected_value), 0
        else:  # Compare orders of magnitude for values spanning many decades.
            measured, expected, tolerance = math.log10(raw), math.log10(expected_value), 1e-9
    elif tool == "eccentric_orbit_clock":
        radius = 6_371_000 + 500 * (inputs["perigee_km"] + inputs["apogee_km"])
        gm = 398_600_441_800_000
        period = math.tau * math.sqrt(radius**3 / gm)
        measured = data["net_us"]
        expected = period * gm * (1 / 6_371_000 - 1.5 / radius) * 1e6 / 299_792_458**2
        tolerance, name = 1e-6, "Analytic orbit average (µs)"
    else:
        # Fixed reference values for the bounded scenarios above.
        references = {
            "gravity_clock": ("delta_ps", math.copysign(94.3, inputs.get("height_m", 1)), 0.05, "Height control (ps)"),
            "causality_check": ("interval_s2", {0: 0, 0.25: 0.5625, -0.25: -0.4375}.get(inputs.get("margin_s")), 1e-12, "Light-cone interval (s²)"),
            "velocity_clock": ("lag_s", 0 if inputs.get("speed_fraction") == 0 else 4, 1e-9, "Clock lag control (s)"),
            "round_trip_clock": ("difference_years", 4 if inputs.get("distance_ly") == 4 else 2, 1e-9, "Reunion age difference (years)"),
            "orbit_clock": ("net_us", 38.5 if inputs.get("altitude_km") == 20_200 else 0, 0.05, "Circular-orbit reference (µs)"),
        }
        if tool not in references:
            # No separate closed form here: the calculator's own built-in benchmarks are the check. A missing
            # entry must never stop the research thread (it did, for nonlinear_qm).
            checks = data.get("benchmarks") or {}
            passed = bool(checks) and all(checks.values())
            return {"passed": passed, "summary": f"Built-in benchmarks for {tool}: "
                    + (", ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in checks.items()) or "none recorded") + "."}
        key, expected, tolerance, name = references[tool]
        measured = data[key]
    passed = math.isclose(measured, expected, rel_tol=0, abs_tol=tolerance)
    return {"passed": passed, "summary": f"{name}: expected {expected:.8g}, calculated {measured:.8g}, tolerance ±{tolerance:g}."}

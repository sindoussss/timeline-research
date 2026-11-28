"""Fixed symbolic and numerical benchmarks executed in a bounded child process."""

import json
import math
import os
import site
import subprocess
import sys
import tempfile
from pathlib import Path


_C = 299_792_458
_DAY_S = 86_400
_EARTH_RADIUS_M = 6_371_000
_EARTH_GM = 398_600_441_800_000
_MAX_DURATION_S = 1e12
_TIMEOUT_S = 5
_MAX_INPUT_BYTES = 2048
_MAX_SOLVE_SPEED = 0.999999
_ORBIT_SAMPLES = 65
_MAX_ORBIT_EVALUATIONS = 4096
_SCIPY_TOOLS = frozenset({"target_clock_offset", "eccentric_orbit_clock"})


def _failed(name, detail):
    return {"name": name if isinstance(name, str) else "", "status": "fail", "detail": detail}


def _benchmark(name, detail, data, checks, sympy, equation):
    return {
        "name": name,
        "status": "pass" if all(checks.values()) else "fail",
        "detail": detail,
        "data": {
            **data,
            "benchmarks": checks,
            "symbolic": {"engine": "SymPy", "version": sympy.__version__, "equation": equation},
        },
    }


def _gravity_clock(sympy, height_m, duration_s):
    height, duration, gravity, light_speed = sympy.symbols("h T g c", real=True)
    fractional_shift = gravity * height / light_speed**2
    delta = duration * fractional_shift
    constants = {gravity: sympy.Rational(981, 100), light_speed: _C}
    inputs = {**constants, height: sympy.Rational(height_m), duration: sympy.Rational(duration_s)}
    nominal_ps = 10**12 * delta.subs({**constants, height: 10, duration: _DAY_S})
    delta_s = delta.subs(inputs)
    return _benchmark(
        "gravity_clock",
        "Numerical benchmark for stationary clocks near Earth's surface using constant g = 9.81 m/s². "
        "The time difference is the test clock's elapsed time minus the reference clock's elapsed time.",
        {
            "height_m": height_m,
            "duration_s": duration_s,
            "fractional_shift": float(fractional_shift.subs(inputs)),
            "delta_s": float(delta_s),
            "delta_ps": float(10**12 * delta_s),
        },
        {
            "ten_meters_one_day": math.isclose(nominal_ps, 94.3, rel_tol=0, abs_tol=0.05),
            "zero_height": delta.subs(height, 0) == 0,
            "reversed_height": bool(nominal_ps > 0) and 10**12 * delta.subs(
                {**constants, height: -10, duration: _DAY_S}
            ) == -nominal_ps,
            "symbolic_height_reversal": delta.subs(height, -height) == -delta,
        },
        sympy,
        f"delta_tau = {delta}",
    )


def _velocity_clock(sympy, speed_fraction, duration_s):
    beta, duration = sympy.symbols("beta T", real=True)
    rate = sympy.sqrt(1 - beta**2)
    gamma = 1 / rate
    proper = duration * rate
    # Rationalizing 1 - rate avoids losing small, nonzero clock lags.
    lag = duration * beta**2 / (1 + rate)
    expressions = gamma, proper, lag
    inputs = {beta: sympy.Rational(speed_fraction), duration: sympy.Rational(duration_s)}
    gamma_value, proper_s, lag_s = (float(expr.subs(inputs)) for expr in expressions)
    rest = tuple(expr.subs({beta: 0, duration: 20}) for expr in expressions)
    fast = tuple(expr.subs({beta: sympy.Rational(3, 5), duration: 20}) for expr in expressions)
    return _benchmark(
        "velocity_clock",
        "Numerical benchmark for a clock moving at constant speed in an inertial frame. "
        "Elapsed time is measured along that clock's path, with the comparison duration in the lab frame.",
        {
            "speed_fraction": speed_fraction,
            "duration_s": duration_s,
            "gamma": gamma_value,
            "proper_s": proper_s,
            "lag_s": lag_s,
        },
        {
            "rest": rest == (1, 20, 0),
            "sixty_percent_c": fast == (sympy.Rational(5, 4), 16, 4),
            "symbolic_proper_time_invariant": sympy.expand(proper**2 + (beta * duration)**2 - duration**2) == 0,
            "symbolic_lag_identity": sympy.simplify(lag - (duration - proper)) == 0,
        },
        sympy,
        f"tau = {proper}",
    )


def _causality_check(sympy, margin_s):
    margin = sympy.Symbol("m", real=True)
    arrival = 1 + margin
    interval = sympy.factor(arrival**2 - 1)
    exact_margin = sympy.Rational(margin_s)
    arrival_s = arrival.subs(margin, exact_margin)
    interval_s2 = interval.subs(margin, exact_margin)
    relation = "spacelike"
    if interval_s2 >= 0:
        direction = "future-directed" if arrival_s > 0 else "past-directed"
        relation = f"{direction} {'null' if interval_s2 == 0 else 'timelike'}"
    return _benchmark(
        "causality_check",
        "Numerical benchmark for two events one light-second apart in flat spacetime. "
        "The arrival margin is measured relative to the first light signal from the emission event.",
        {
            "margin_s": margin_s,
            "separation_m": _C,
            "arrival_s": float(arrival_s),
            "interval_s2": float(interval_s2),
            "future_causal": margin_s >= 0,
            "relation": relation,
        },
        {
            "null_arrival": interval.subs(margin, 0) == 0,
            "early_arrival": interval.subs(margin, -sympy.Rational(1, 4)) == -sympy.Rational(7, 16),
            "later_arrival": interval.subs(margin, sympy.Rational(1, 4)) == sympy.Rational(9, 16),
            "symbolic_null_boundaries": sympy.solve(interval, margin) == [-2, 0],
        },
        sympy,
        f"interval_s2 = {interval}",
    )


def _round_trip_clock(sympy, distance_ly, speed_fraction):
    distance, beta = sympy.symbols("d beta", positive=True)
    earth = 2 * distance / beta
    rate = sympy.sqrt(1 - beta**2)
    traveler = earth * rate
    difference = 2 * distance * beta / (1 + rate)
    expressions = earth, traveler, difference
    inputs = {distance: sympy.Rational(distance_ly), beta: sympy.Rational(speed_fraction)}
    earth_years, traveler_years, difference_years = (float(expr.subs(inputs)) for expr in expressions)
    reference = {distance: 1, beta: sympy.Rational(4, 5)}
    return _benchmark(
        "round_trip_clock",
        "Flat-spacetime benchmark with Earth treated as inertial. The traveler moves at constant speed on each leg "
        "and turns around instantaneously. Departure, turnaround, and arrival acceleration take zero time in this model.",
        {
            "distance_ly": distance_ly,
            "speed_fraction": speed_fraction,
            "earth_years": earth_years,
            "traveler_years": traveler_years,
            "difference_years": difference_years,
            "source_url": "https://www.einstein-online.info/en/spotlight/Twins/",
        },
        {
            "one_light_year_at_eighty_percent_c": (
                tuple(expr.subs(reference) for expr in expressions)
                == (sympy.Rational(5, 2), sympy.Rational(3, 2), 1)
            ),
            "symbolic_reunion_difference": sympy.simplify(difference - (earth - traveler)) == 0,
        },
        sympy,
        f"Earth years = {earth}, traveler years = {traveler}",
    )


def _orbit_clock(sympy, altitude_km, duration_days):
    radius, surface, gm, light_speed = sympy.symbols("r R GM c", positive=True)
    gravitational_rate = gm * (1 / surface - 1 / radius) / light_speed**2
    speed_squared = gm / radius
    kinematic_rate = -speed_squared / (2 * light_speed**2)
    net_rate = gravitational_rate + kinematic_rate
    constants = {surface: _EARTH_RADIUS_M, gm: _EARTH_GM, light_speed: _C}
    inputs = {**constants, radius: _EARTH_RADIUS_M + 1000 * sympy.Rational(altitude_km)}
    microseconds = 10**6 * _DAY_S * sympy.Rational(duration_days)
    gravitational_us, kinematic_us, net_us = (
        float(microseconds * rate.subs(inputs)) for rate in (gravitational_rate, kinematic_rate, net_rate)
    )
    nominal_rate = net_rate.subs({**constants, radius: _EARTH_RADIUS_M + 20_200_000})
    return _benchmark(
        "orbit_clock",
        "First-order weak-field, slow-motion benchmark for a circular orbit around a spherical, nonrotating Earth "
        "(mean radius 6,371 km). Offsets compare the satellite clock with a static surface clock. "
        "The model omits Earth's rotation, oblateness, and orbital eccentricity.",
        {
            "altitude_km": altitude_km,
            "duration_days": duration_days,
            "orbital_speed_km_s": float(sympy.sqrt(speed_squared.subs(inputs)) / 1000),
            "gravitational_us": gravitational_us,
            "kinematic_us": kinematic_us,
            "net_us": net_us,
            "net_us_per_day": float(10**6 * _DAY_S * net_rate.subs(inputs)),
            "source_url": "https://doi.org/10.12942/lrr-2003-1",
        },
        {
            "gps_like_orbit": math.isclose(10**6 * _DAY_S * nominal_rate, 38.5, rel_tol=0, abs_tol=0.05),
            "symbolic_equal_rate_radius": net_rate.subs(radius, 3 * surface / 2) == 0,
        },
        sympy,
        f"fractional clock shift = {net_rate}, r = R + altitude",
    )


def _numerical_result(name, detail, data, scipy, method, scope, source_url, *, passed=True):
    return {
        "name": name,
        "status": "pass" if passed else "fail",
        "detail": f"{detail} {scope}",
        "data": {
            **data,
            "source_url": source_url,
            "numeric": {"engine": "SciPy", "version": scipy.__version__, "method": method, "scope": scope},
        },
    }


def _target_clock_offset(scipy, target_lag_s, duration_s):
    from scipy.optimize import brentq

    def lag(speed):
        rate = math.sqrt((1 - speed) * (1 + speed))
        return duration_s * speed * speed / (1 + rate)

    limit = lag(_MAX_SOLVE_SPEED)
    if target_lag_s > limit:
        return _failed("target_clock_offset", f"At the tool's speed limit of {_MAX_SOLVE_SPEED:g}c, "
                       f"the maximum lag over {duration_s:g} s is {limit:.8g} s. "
                       "Enter a smaller lag or a longer duration.")

    # This upper bracket is at most twice the estimate for a small lag.
    # The split square root keeps the bracket representable for tiny inputs.
    upper = min(_MAX_SOLVE_SPEED, 2 * math.sqrt(target_lag_s) / math.sqrt(duration_s))
    speed = brentq(lambda beta: lag(beta) - target_lag_s, 0, upper,
                   xtol=math.ulp(0.0), maxiter=128)
    lag_s = lag(speed)
    speed_km_s = speed * _C / 1000
    return _numerical_result(
        "target_clock_offset",
        f"A speed of {speed:.8g} times the speed of light ({speed_km_s:.8g} km/s) gives "
        f"a lag of {lag_s:.8g} s over {duration_s:.8g} s.",
        {"duration_s": duration_s, "target_lag_s": target_lag_s, "lag_s": lag_s,
         "speed_fraction": speed, "speed_km_s": speed_km_s, "max_speed_fraction": _MAX_SOLVE_SPEED},
        scipy, "brentq", "The model compares constant-speed motion with a clock at rest in an inertial frame.",
        "https://www.einstein-online.info/en/spotlight/light-clocks-time-dilation/",
    )


def _eccentric_orbit_clock(scipy, perigee_km, apogee_km):
    from scipy.integrate import solve_ivp

    closest_m = _EARTH_RADIUS_M + 1000 * perigee_km
    farthest_m = _EARTH_RADIUS_M + 1000 * apogee_km
    semimajor_m = (closest_m + farthest_m) / 2
    eccentricity = (farthest_m - closest_m) / (2 * semimajor_m)

    # Scale distances by the semimajor axis and time by the period divided by 2π.
    time_unit_s = math.sqrt(semimajor_m**3 / _EARTH_GM)
    offset_unit_us = 1e6 * time_unit_s * _EARTH_GM / (semimajor_m * _C**2)
    initial_radius = closest_m / semimajor_m
    initial_speed = math.sqrt(2 / initial_radius - 1)
    surface_potential = semimajor_m / _EARTH_RADIUS_M
    evaluations = 0

    def dynamics(_time, state):
        nonlocal evaluations
        evaluations += 1
        if evaluations > _MAX_ORBIT_EVALUATIONS:
            raise RuntimeError("The orbit integration reached its evaluation limit.")
        x, y, vx, vy, _offset = state
        radius = math.hypot(x, y)
        acceleration = -1 / radius**3
        clock_rate = surface_potential - 1 / radius - (vx**2 + vy**2) / 2
        return vx, vy, x * acceleration, y * acceleration, clock_rate

    sample_step = math.tau / (_ORBIT_SAMPLES - 1)
    times = [math.tau * (index / (_ORBIT_SAMPLES - 1)) for index in range(_ORBIT_SAMPLES)]
    solution = solve_ivp(dynamics, (0, math.tau), (initial_radius, 0, 0, initial_speed, 0),
                         method="DOP853", rtol=1e-10, atol=1e-12, max_step=sample_step, t_eval=times)
    if not solution.success or len(solution.t) != _ORBIT_SAMPLES:
        return _failed("eccentric_orbit_clock", "The integration stopped before completing a revolution.")

    offsets = [float(offset * offset_unit_us) for offset in solution.y[4]]
    net_us = offsets[-1]
    period_s = time_unit_s * math.tau
    # The orbit averages are <1/r> = 1/a and <v²> = GM/a, just as for a circular orbit at a.
    circular_net_us = math.tau * (surface_potential - 1.5) * offset_unit_us
    closure_m = math.hypot(solution.y[0, -1] - initial_radius, solution.y[1, -1]) * semimajor_m
    comparison_error_us = abs(net_us - circular_net_us)
    checks = {"orbit_closure": closure_m <= semimajor_m * 1e-7,
              "analytic_average": comparison_error_us <= 1e-6}
    passed = all(checks.values())
    detail = (f"Over one orbit ({period_s / 3600:.6g} hours), the clock offset is {net_us:+.6g} µs "
              f"relative to a static clock at Earth's surface. The circular prediction at the same "
              f"semimajor axis is {circular_net_us:+.6g} µs.")
    if not passed:
        detail = "The integration missed an orbit closure or clock offset tolerance. " + detail
    return _numerical_result(
        "eccentric_orbit_clock", detail,
        {"perigee_km": perigee_km, "apogee_km": apogee_km, "semimajor_km": semimajor_m / 1000,
         "eccentricity": eccentricity, "period_s": period_s, "net_us": net_us,
         "circular_net_us": circular_net_us, "comparison_error_us": comparison_error_us,
         "closure_m": closure_m, "offset_samples_us": offsets, "benchmarks": checks},
        scipy, "solve_ivp (DOP853)",
        "The model uses a spherical, nonrotating Earth and the first-order weak-field clock rate.",
        "https://doi.org/10.12942/lrr-2003-1", passed=passed,
    )


# Time-travel feasibility checks. Order-of-magnitude estimates from published arguments, not new physics.
_HBAR = 1.054_571_817e-34       # J s (CODATA 2018)
_G = 6.674_30e-11               # m^3 kg^-1 s^-2 (CODATA 2018)
_PLANCK_LENGTH = math.sqrt(_HBAR * _G / _C**3)
_ATOMIC_SPACING_M = 1e-10       # Plates cannot be closer than about one atom apart.
_PROTON_RADIUS_M = 8.41e-16
_WARP_ENERGY_KG = 6.2e62        # Pfenning & Ford (1997), 100 m bubble, per unit bubble speed in c.
IDEA_TOOLS = ("wormhole_qei", "casimir_throat", "ctc_qubit", "warp_wall_qei")
# Travel into the future is proven; these tools estimate what it would take to build a trip.
FUTURE_TOOLS = ("time_jump_energy", "relativistic_rocket", "light_sail", "black_hole_time")
_WORLD_ENERGY_J = 6.0e20        # About one year of world primary energy use (roughly 600 EJ), order of magnitude.
_SOLAR_MASS_KG = 1.989e30
_G_EARTH = 9.81


# Time loops that general relativity allows without a wormhole, and what stops each one. These are the routes
# physicists argue about; each check reports the published obstacle and the lab's own arithmetic.
# Charnock, Avgoustidis, Copeland and Moss (2016, Phys. Rev. D 93, 123503), from Planck 2015 temperature and
# polarisation: "Gmu<1.1x10^-7" for ordinary string networks. Planck 2013 (A&A 571, A25) gave 1.5e-7 at 95%.
_GOTT_BOUND = 1.1e-7
_THORNE_SPIN = 0.998        # Thorne (1974): accretion spins a black hole up to about a* = 0.998.


def _gott_strings(sympy, string_tension):
    """Gott's time machine: two cosmic strings passing each other fast enough make a closed timelike curve."""
    x, gamma = sympy.symbols("x gamma", positive=True)            # x = G*mu/c^2
    needed = 1 / sympy.sin(4 * sympy.pi * x)                       # Gott (1991): gamma * sin(4 pi G mu / c^2) > 1
    gamma_value = float(needed.subs(x, string_tension))
    speed = math.sqrt(1 - 1 / gamma_value**2)
    observed = float(needed.subs(x, _GOTT_BOUND))
    allowed = string_tension <= _GOTT_BOUND
    summary = (f"Two strings with G*mu/c^2 = {string_tension:.3g} (each removes an angle of {_sci(8 * math.pi * string_tension)} "
               f"radians from space) make a time loop only if each moves with Lorentz factor above {_sci(gamma_value)} "
               f"({speed:.12g} of light speed). "
               + ("" if allowed else f"Strings that heavy are excluded by the cosmic microwave background, which allows "
                                     f"G*mu/c^2 up to {_GOTT_BOUND:.2g}. ")
               + f"At the heaviest tension the microwave background allows ({_GOTT_BOUND:.2g}) they would need a "
               f"Lorentz factor of {_sci(observed)}. Worse, a pair moving that fast has "
               "a total momentum faster than light (Carroll, Farhi and Guth 1992; Deser, Jackiw and 't Hooft 1992): it "
               "cannot be built from any matter that moves slower than light, and in a closed universe it collapses "
               "before the loop forms. Ruled out as a way to build a time machine.")
    return _benchmark(
        "gott_strings",
        "Gott (1991) cosmic-string time machine, with the obstacle found by Carroll, Farhi and Guth (1992). " + summary,
        {"string_tension": string_tension, "lorentz_factor_needed": gamma_value, "speed_needed_c": speed,
         "observational_bound": _GOTT_BOUND, "lorentz_factor_at_bound": observed, "tension_allowed": allowed,
         "tachyonic_pair": True, "feasible": False, "summary": summary,
         "reference": "https://doi.org/10.1103/PhysRevLett.66.1126"},
        {"light_strings_need_ultra_relativistic_speed": sympy.limit(needed * 4 * sympy.pi * x, x, 0) == 1,
         "eighth_tension_needs_any_speed": sympy.simplify(needed.subs(x, sympy.Rational(1, 8)) - 1) == 0},
        sympy, "gamma > 1/sin(4*pi*G*mu/c^2)",
    )


def _kerr_ctc(sympy, spin):
    """Where a spinning black hole has closed timelike curves, and what lies in the way."""
    r, a = sympy.symbols("r a", real=True)                        # units of G*M/c^2
    outer, inner = 1 + sympy.sqrt(1 - a**2), 1 - sympy.sqrt(1 - a**2)
    boundary = r**3 + a**2 * r + 2 * a**2                         # g_phiphi * r in the equatorial plane
    roots = [float(root) for root in sympy.Poly(boundary.subs(a, sympy.nsimplify(spin)), r).nroots()
             if abs(sympy.im(root)) < 1e-12]
    edge = min(roots)
    r_out, r_in = float(outer.subs(a, spin)), float(inner.subs(a, spin))
    reachable_spin = spin <= _THORNE_SPIN
    summary = (f"For spin a* = {spin:g}, closed timelike curves exist only at negative radius, between r = {edge:.4g} "
               f"and 0 (in units of GM/c^2), through the ring singularity and behind both horizons "
               f"(outer {r_out:.4g}, inner {r_in:.4g}). To reach them a traveller must cross the inner horizon. In a "
               "real black hole, infalling radiation makes the mass there grow without limit (mass inflation, Poisson "
               "and Israel 1990), and beyond it Einstein's equations no longer decide what spacetime does (Dafermos "
               "and Luk 2017). " + ("" if reachable_spin else f"Spin above {_THORNE_SPIN} is also more than accretion "
                                                             "can reach (Thorne 1974). ")
               + "So the time loops lie outside known physics, and nothing can come back out to use them.")
    return _benchmark(
        "kerr_ctc",
        "Closed timelike curves inside a Kerr black hole (equatorial plane, Boyer-Lindquist radius). " + summary,
        {"spin": spin, "ctc_edge_radius": edge, "outer_horizon": r_out, "inner_horizon": r_in,
         "reachable_spin": reachable_spin, "outside_known_physics": True, "feasible": False, "summary": summary,
         "reference": "https://doi.org/10.1103/PhysRevD.41.1796"},
        {"horizons_multiply_to_spin_squared": sympy.simplify(outer * inner - a**2) == 0,
         "loops_need_negative_radius": edge < 0,
         "loops_shrink_without_spin": sympy.limit(sympy.cbrt(2 * a**2), a, 0) == 0},
        sympy, "g_phiphi = r^2 + a^2 + 2 M a^2 / r < 0",
    )


def _time_machine_horizon(sympy, mouth_speed_c):
    """A wormhole becomes a time machine once one mouth has aged less than light takes to cross the gap."""
    v, gap, trip = sympy.symbols("v D T", positive=True)          # v in units of c, D the mouths' gap in light-seconds
    offset = trip * (1 - sympy.sqrt(1 - v**2))                      # twin-paradox lag of the moving mouth
    needed = sympy.solve(sympy.Eq(offset, gap), trip)[0]
    trip_s = float(needed.subs({v: mouth_speed_c, gap: 1 / _C}))  # mouths 1 m apart
    summary = (f"If one mouth of a wormhole travels out and back at {mouth_speed_c:g}c, its clock falls behind. With "
               f"the mouths 1 m apart, a time machine forms once the trip has lasted {_sci(trip_s)} s, when the lag "
               "reaches the light-crossing time of the gap (Morris, Thorne and Yurtsever 1988). Just before that, light "
               "and vacuum fluctuations can loop through the wormhole again and again, and the calculated energy "
               "density grows without limit (Kim and Thorne 1991; Hawking 1992, chronology protection). Whether "
               "quantum gravity stops it or lets the machine form is not known, and the throat itself still needs the "
               "negative energy that quantum energy limits forbid above the Planck length. Outside known physics.")
    return _benchmark(
        "time_machine_horizon",
        "Wormhole time machine and the chronology horizon. " + summary,
        {"mouth_speed_c": mouth_speed_c, "trip_needed_s": trip_s, "gap_m": 1.0, "outside_known_physics": True,
         "feasible": False, "summary": summary, "reference": "https://doi.org/10.1103/PhysRevD.43.3929"},
        {"no_lag_without_motion": sympy.limit(offset, v, 0) == 0,
         "light_speed_trip_equals_gap": sympy.limit(needed, v, 1) == gap},
        sympy, "T (1 - sqrt(1 - v^2/c^2)) = D/c",
    )


def _time_jump_energy(sympy, speed_fraction, ship_mass_t):
    """Kinetic energy to reach a speed, and how much faster Earth's clock runs than the ship's."""
    beta, mass, c = sympy.symbols("beta m c", positive=True)
    gamma = 1 / sympy.sqrt(1 - beta**2)
    energy = (gamma - 1) * mass * c**2
    values = {beta: sympy.Float(speed_fraction), mass: ship_mass_t * 1000, c: _C}
    gamma_value, energy_value = float(gamma.subs(values)), float(energy.subs(values))
    world_years = energy_value / _WORLD_ENERGY_J
    feasible = energy_value <= 0.01 * _WORLD_ENERGY_J
    summary = (f"At {speed_fraction:g}c, each year on board is {gamma_value:.3g} years on Earth. Getting a "
               f"{ship_mass_t:g} t ship to that speed takes {_sci(energy_value)} J, about {_sci(world_years)} years of "
               "the whole world's energy use, before counting fuel, braking or the trip home. "
               + ("That is within 1% of a year of world energy." if feasible else
                  "That is far more than 1% of a year of world energy, the lab's 'within reach' line."))
    return _benchmark(
        "time_jump_energy", "Energy needed for a trip into the future by speed (special relativity). " + summary,
        {"speed_fraction": speed_fraction, "ship_mass_t": ship_mass_t, "gamma": gamma_value,
         "earth_years_per_ship_year": gamma_value, "energy_j": energy_value, "world_energy_years": world_years,
         "feasible": feasible, "summary": summary},
        {"newtonian_limit": sympy.limit(energy / (mass * c**2 * beta**2 / 2), beta, 0) == 1,
         "energy_grows_without_bound": bool(gamma.subs(beta, sympy.Rational(999999, 1000000)) > 700)},
        sympy, f"E = {energy}",
    )


def _relativistic_rocket(sympy, speed_fraction, exhaust_fraction):
    """Fuel needed: the relativistic rocket equation for speeding up, stopping, coming back and stopping again."""
    beta, u = sympy.symbols("beta u", positive=True)
    one_burn = ((1 + beta) / (1 - beta)) ** (1 / (2 * u))
    ratio = float(one_burn.subs({beta: sympy.Float(speed_fraction), u: sympy.Float(exhaust_fraction)}))
    round_trip = ratio ** 4
    gamma = 1 / math.sqrt(1 - speed_fraction**2)
    feasible = round_trip <= 1000
    summary = (f"With exhaust at {exhaust_fraction:g}c, reaching {speed_fraction:g}c needs a starting mass {_sci(ratio)} "
               f"times the final mass for one burn, and {_sci(round_trip)} times for a full round trip (four burns). "
               f"Each year on board would be {gamma:.3g} years on Earth. "
               + ("A round-trip mass ratio under 1,000 is the lab's 'within reach' line." if feasible else
                  "That is far beyond the lab's 'within reach' line of a round-trip mass ratio of 1,000."))
    return _benchmark(
        "relativistic_rocket", "Relativistic rocket equation (Ackeret 1946). " + summary,
        {"speed_fraction": speed_fraction, "exhaust_fraction": exhaust_fraction, "mass_ratio_one_burn": ratio,
         "mass_ratio_round_trip": round_trip, "earth_years_per_ship_year": gamma, "feasible": feasible,
         "summary": summary},
        {"reduces_to_tsiolkovsky": sympy.simplify(sympy.limit(sympy.log(one_burn) / beta, beta, 0) - 1 / u) == 0,
         "photon_rocket_limit": sympy.simplify(one_burn.subs(u, 1) - sympy.sqrt((1 + beta) / (1 - beta))) == 0},
        sympy, f"m0/m1 = {one_burn}",
    )


def _light_sail(sympy, laser_power_gw, sail_mass_g, speed_fraction):
    """Laser-pushed light sail (Breakthrough Starshot style), non-relativistic estimate."""
    power, mass, c, beta = sympy.symbols("P m c beta", positive=True)
    acceleration = 2 * power / (mass * c)
    duration = beta * c / acceleration
    values = {power: laser_power_gw * 1e9, mass: sail_mass_g / 1000, c: _C, beta: sympy.Float(speed_fraction)}
    a_value, t_value = float(acceleration.subs(values)), float(duration.subs(values))
    g_load = a_value / _G_EARTH
    gamma = 1 / math.sqrt(1 - speed_fraction**2)
    feasible = g_load <= 10
    summary = (f"A {laser_power_gw:g} GW laser pushes a {sail_mass_g:g} g sail at {_sci(g_load)} g, reaching "
               f"{speed_fraction:g}c in {_sci(t_value)} s. On board, each year is {gamma:.4g} years on Earth. "
               + ("A person could survive that acceleration." if feasible else
                  "No person survives more than about 10 g for long, so this carries probes, not people."))
    return _benchmark(
        "light_sail", "Laser light-sail estimate for a perfectly reflecting sail (Lubin 2016). " + summary,
        {"laser_power_gw": laser_power_gw, "sail_mass_g": sail_mass_g, "speed_fraction": speed_fraction,
         "acceleration_m_s2": a_value, "g_load": g_load, "time_to_speed_s": t_value,
         "earth_years_per_ship_year": gamma, "feasible": feasible, "summary": summary},
        {"force_is_twice_power_over_c": sympy.simplify(acceleration * mass - 2 * power / c) == 0},
        sympy, f"a = {acceleration}",
    )


def _black_hole_time(sympy, bh_mass_solar, radius_rs):
    """Time slowing in a circular orbit around a black hole, and whether a person survives the tides."""
    x = sympy.symbols("x", positive=True)
    orbit_rate = sympy.sqrt(1 - sympy.Rational(3, 2) / x)
    rs = 2 * _G * bh_mass_solar * _SOLAR_MASS_KG / _C**2
    if radius_rs <= 1.5:
        raise ValueError("No circular orbit exists at or inside 1.5 Schwarzschild radii.")
    rate = float(orbit_rate.subs(x, sympy.Float(radius_rs)))
    radius_m = radius_rs * rs
    tidal = 2 * _G * bh_mass_solar * _SOLAR_MASS_KG * 2 / radius_m**3   # stretch across a 2 m body
    stable = radius_rs >= 3
    feasible = stable and tidal <= 10 * _G_EARTH
    summary = (f"In a circular orbit at {radius_rs:g} times the event-horizon radius of a {_sci(bh_mass_solar)} solar-mass "
               f"black hole, each year in orbit is {1 / rate:.3g} years far away. The tidal stretch on a person is "
               f"{_sci(tidal / _G_EARTH)} g. "
               + ("" if stable else "Orbits inside 3 horizon radii are unstable. ")
               + ("A person could survive this orbit." if feasible else "A person could not survive or keep this orbit.")
               + " The nearest suitable black hole is thousands of light years away.")
    return _benchmark(
        "black_hole_time", "Schwarzschild circular-orbit time dilation and tidal acceleration. " + summary,
        {"bh_mass_solar": bh_mass_solar, "radius_rs": radius_rs, "clock_rate": rate,
         "earth_years_per_ship_year": 1 / rate, "tidal_g": tidal / _G_EARTH, "stable_orbit": stable,
         "feasible": feasible, "summary": summary},
        {"flat_far_away": sympy.limit(orbit_rate, x, sympy.oo) == 1,
         "photon_sphere": sympy.solve(sympy.Eq(orbit_rate, 0), x) == [sympy.Rational(3, 2)]},
        sympy, f"dtau/dt = {orbit_rate}",
    )


def _sci(value):
    return f"{value:.3g}"


def _planck_note(throat_radius_m):
    """Below the Planck length, general relativity with quantum fields on curved spacetime is not trusted, so neither
    a pass nor a fail from those formulas means anything there."""
    if throat_radius_m >= _PLANCK_LENGTH:
        return ""
    return (f"A {_sci(throat_radius_m)} m throat is smaller than the Planck length ({_sci(_PLANCK_LENGTH)} m), "
            "where no tested physics applies, so this result is outside known physics rather than a verdict. ")


# The flat-space quantum inequality only applies when the observer samples for a time short compared with the
# throat's curvature time b/c: tau = x*b/c with x much less than 1. The throat passes when x <= ratio, where ratio is
# the time the negative energy may last divided by b/c, so the radius limit is R1/x**2 with R1 at x = 1. The lab
# used to take x = 1, the strictest reading. Below x = 0.01 the flat-space bound says too little to count, so a
# throat passes only if it is allowed at a sampling fraction of 0.01 or more. That floor is an estimate, not a
# theorem (Ford and Roman 1996; a lesson checked in this lab, taught via ChatGPT).
SHORT_SAMPLING = 0.01


def _qei_sampling_text(ratio_value, boundary_m):
    short_m = boundary_m / SHORT_SAMPLING**2
    if ratio_value >= 1:
        return "The bound is satisfied even when sampling for the whole light-crossing time."
    if ratio_value >= SHORT_SAMPLING:
        return (f"The bound is satisfied only if the observer samples for at most {_sci(ratio_value)} of the "
                "light-crossing time, which the argument allows (it needs a fraction well below 1); an "
                "order-of-magnitude estimate, not a proof that the throat can stay open.")
    return (f"The bound is violated unless the sampling time is below {_sci(ratio_value)} of the light-crossing "
            f"time, too short for the argument to say anything: the throat cannot stay open. Throats pass only below "
            f"about {_sci(short_m)} m (sampling fraction 0.01) to {_sci(boundary_m)} m (fraction 1).")


def _wormhole_qei(sympy, throat_radius_m):
    """Ford–Roman argument: how long the throat's negative energy may last versus the light-crossing time."""
    b, hbar, grav, c = sympy.symbols("b hbar G c", positive=True)
    rho = c**4 / (8 * sympy.pi * grav * b**2)                     # |energy density| at a zero-tidal throat
    tau = (3 * hbar / (32 * sympy.pi**2 * c**3 * rho)) ** sympy.Rational(1, 4)
    ratio = sympy.simplify(tau / (b / c))
    boundary = sympy.solve(sympy.Eq(ratio, 1), b)[0]
    values = {hbar: _HBAR, grav: _G, c: _C, b: throat_radius_m}
    rho_value, tau_value, ratio_value = (float(expr.subs(values)) for expr in (rho, tau, ratio))
    boundary_m = float(boundary.subs(values))
    short_m = boundary_m / SHORT_SAMPLING**2
    allowed = ratio_value >= SHORT_SAMPLING
    note = _planck_note(throat_radius_m)
    summary = note + (f"A {_sci(throat_radius_m)} m throat needs negative energy density {_sci(rho_value)} J/m³. "
               f"Quantum energy inequalities let that last about {_sci(tau_value)} s, "
               f"{_sci(ratio_value)} times the light-crossing time. " + _qei_sampling_text(ratio_value, boundary_m)
               + f" The radius limit is {_sci(boundary_m)} m divided by the square of the sampling fraction: "
               f"{_sci(short_m)} m ({_sci(short_m / _PLANCK_LENGTH)} Planck lengths) at a fraction of 0.01.")
    return _benchmark(
        "wormhole_qei",
        "Order-of-magnitude feasibility check (Ford and Roman 1996) for a zero-tidal-force Morris–Thorne throat, "
        "using the flat-spacetime quantum energy inequality for a massless scalar field, sampled over a fraction "
        "of the light-crossing time. " + summary,
        {"throat_radius_m": throat_radius_m, "energy_density_j_m3": rho_value, "max_duration_s": tau_value,
         "crossing_time_s": throat_radius_m / _C, "ratio": ratio_value, "allowed": allowed,
         "allowed_at_light_crossing": ratio_value >= 1, "max_sampling_fraction": ratio_value,
         "below_planck_length": bool(note), "boundary_radius_m": boundary_m, "boundary_short_sampling_m": short_m,
         "summary": summary, "reference": "https://doi.org/10.1103/PhysRevD.53.5496"},
        {"ratio_scales_as_inverse_root_b": sympy.simplify(sympy.diff(sympy.log(ratio), b) * b + sympy.Rational(1, 2)) == 0,
         "boundary_is_planck_scale": sympy.simplify(boundary - sympy.sqrt(3 * hbar * grav / (4 * sympy.pi * c**3))) == 0,
         "limit_scales_as_inverse_square_fraction": abs(short_m * SHORT_SAMPLING**2 / boundary_m - 1) < 1e-12},
        sympy, f"tau/(b/c) = {ratio}; pass if x <= tau/(b/c) with x >= {SHORT_SAMPLING}",
    )


def _casimir_throat(sympy, throat_radius_m):
    """Plate gap whose Casimir energy density matches the throat's required negative energy density."""
    b, a, hbar, grav, c = sympy.symbols("b a hbar G c", positive=True)
    casimir = sympy.pi**2 * hbar * c / (720 * a**4)
    needed = c**4 / (8 * sympy.pi * grav * b**2)
    gap = sympy.solve(sympy.Eq(casimir, needed), a)[0]
    values = {hbar: _HBAR, grav: _G, c: _C, b: throat_radius_m}
    gap_m = float(gap.subs(values))
    smallest_throat = float(sympy.solve(sympy.Eq(gap, _ATOMIC_SPACING_M), b)[0].subs(values))
    mass_scale_kg = throat_radius_m * _C**2 / (2 * _G)
    gap_ok = gap_m >= _ATOMIC_SPACING_M
    # Matching the energy density is not enough: quantum energy inequalities (Ford and Roman 1996) must also let
    # that negative energy last for a sampling time of at least SHORT_SAMPLING of the light-crossing time.
    duration = (3 * hbar / (32 * sympy.pi**2 * c**3 * needed)) ** sympy.Rational(1, 4)
    qei_ratio = float(sympy.simplify(duration / (b / c)).subs(values))
    qei_ok = qei_ratio >= SHORT_SAMPLING
    feasible = gap_ok and qei_ok
    qei_limit_m = math.sqrt(3 * _HBAR * _G / (4 * math.pi * _C**3)) / SHORT_SAMPLING**2
    summary = (f"Casimir plates would need a gap of {_sci(gap_m)} m to match the negative energy density of a "
               f"{_sci(throat_radius_m)} m throat, {_sci(gap_m / _ATOMIC_SPACING_M)} times an atomic spacing. "
               + ("That gap is physically possible." if gap_ok else "That is closer than atoms allow.")
               + f" Quantum energy inequalities let that negative energy last {_sci(qei_ratio)} times the "
               "light-crossing time, " + ("enough for a short sampling time." if qei_ok else "so the throat cannot stay open.")
               + f" Plates an atom apart need a throat above {_sci(smallest_throat)} m, but the quantum limit allows "
               f"only throats below about {_sci(qei_limit_m)} m even with short sampling, so no throat satisfies both. "
               f"The exotic mass scale b·c²/2G is {_sci(mass_scale_kg)} kg here.")
    return _benchmark(
        "casimir_throat",
        "Order-of-magnitude comparison of ideal parallel-plate Casimir energy density with the negative energy "
        "density at a zero-tidal-force throat. " + summary,
        {"throat_radius_m": throat_radius_m, "plate_gap_m": gap_m, "gap_ok": gap_ok, "qei_ratio": qei_ratio,
         "qei_ok": qei_ok, "feasible": feasible,
         "smallest_throat_for_atomic_gap_m": smallest_throat, "mass_scale_kg": mass_scale_kg, "summary": summary,
         "reference": "https://doi.org/10.1119/1.15620"},
        {"gap_scales_as_root_b": sympy.simplify(sympy.diff(sympy.log(gap), b) * b - sympy.Rational(1, 2)) == 0,
         "densities_match": sympy.simplify(casimir.subs(a, gap) - needed) == 0},
        sympy, f"a = {gap}",
    )


def _ctc_qubit(sympy, rotation_deg):
    """Deutsch's consistency condition for one qubit sent around a closed timelike curve."""
    theta = sympy.pi * sympy.Rational(rotation_deg) / 180 if float(rotation_deg).is_integer() else sympy.Float(rotation_deg) * sympy.pi / 180
    gate = sympy.Matrix([[sympy.cos(theta / 2), -sympy.I * sympy.sin(theta / 2)],
                         [-sympy.I * sympy.sin(theta / 2), sympy.cos(theta / 2)]])
    classical = [state for state in (0, 1) if sympy.simplify(sympy.Abs(gate[state, state]) - 1) == 0]
    mixed = sympy.eye(2) / 2
    residual = sympy.simplify(gate * mixed * gate.H - mixed)
    deutsch_ok = residual == sympy.zeros(2, 2)
    summary = ("A classical bit can go around the loop consistently: no paradox." if classical else
               "No classical bit value is consistent (a grandfather paradox), but Deutsch's rule finds a "
               "consistent mixed quantum state, so the loop has a self-consistent solution.")
    return _benchmark(
        "ctc_qubit",
        f"Toy model (Deutsch 1991): a qubit enters a closed timelike curve and is rotated by {rotation_deg:g}° "
        "about X before it meets its past self. " + summary,
        {"rotation_deg": rotation_deg, "classical_states": classical, "classical_consistent": bool(classical),
         "deutsch_consistent": deutsch_ok, "summary": summary,
         "reference": "https://doi.org/10.1103/PhysRevD.44.3197"},
        {"deutsch_fixed_point": deutsch_ok, "unitary": sympy.simplify(gate * gate.H - sympy.eye(2)) == sympy.zeros(2, 2)},
        sympy, "rho = U rho U^dagger",
    )


def _warp_wall_qei(sympy, bubble_speed_c):
    """Pfenning–Ford bound on an Alcubierre bubble wall and the energy it implies."""
    v, lp = sympy.symbols("v l_P", positive=True)
    thickness = 100 * v * lp
    thickness_m = float(thickness.subs({v: bubble_speed_c, lp: _PLANCK_LENGTH}))
    energy_kg = _WARP_ENERGY_KG * bubble_speed_c
    universe_kg = 1.5e53
    summary = (f"At {bubble_speed_c:g}c the bubble wall can be at most about {_sci(thickness_m)} m thick, "
               f"{_sci(thickness_m / _PROTON_RADIUS_M)} proton radii. A 100 m bubble would need about "
               f"{_sci(energy_kg)} kg of negative energy, {_sci(energy_kg / universe_kg)} times the mass of the "
               "visible universe.")
    return _benchmark(
        "warp_wall_qei",
        "Order-of-magnitude bound (Pfenning and Ford 1997) from quantum energy inequalities on an Alcubierre warp "
        "bubble. " + summary,
        {"bubble_speed_c": bubble_speed_c, "max_wall_m": thickness_m, "negative_energy_kg": energy_kg,
         "feasible": thickness_m >= _PROTON_RADIUS_M, "summary": summary,
         "reference": "https://doi.org/10.1088/0264-9381/14/7/011"},
        {"linear_in_speed": sympy.diff(thickness, v) == 100 * lp},
        sympy, "wall <= 100 v l_P",
    )


# Backward information transfer: can one bit be received before it is sent? These checks separate three
# different things: what standard quantum mechanics allows (no signalling), what a physical channel through a
# wormhole would need, and what a model of time loops predicts when it is only simulated.

def _no_signal_qubit(sympy, angle_deg):
    """Bob's statistics on half of a Bell pair, for two measurement choices by Alice (no-signalling theorem)."""
    theta = sympy.pi * sympy.Rational(angle_deg) / 180 if float(angle_deg).is_integer() else sympy.Float(angle_deg) * sympy.pi / 180
    ket0, ket1 = sympy.Matrix([1, 0]), sympy.Matrix([0, 1])
    bell = (sympy.kronecker_product(ket0, ket0) + sympy.kronecker_product(ket1, ket1)) / sympy.sqrt(2)
    rho = bell * bell.H

    def bob_after(basis):
        # Alice measures in `basis` and does not tell Bob the outcome: average over her results.
        total = sympy.zeros(4, 4)
        for vector in basis:
            projector = sympy.kronecker_product(vector * vector.H, sympy.eye(2))
            total += projector * rho * projector
        return sympy.Matrix(2, 2, lambda i, j: total[i, j] + total[2 + i, 2 + j])   # trace out Alice

    z_basis = (ket0, ket1)
    tilted = (sympy.cos(theta / 2) * ket0 + sympy.sin(theta / 2) * ket1, -sympy.sin(theta / 2) * ket0 + sympy.cos(theta / 2) * ket1)
    bob_z, bob_tilted = bob_after(z_basis), sympy.simplify(bob_after(tilted))
    signal = float(abs(sympy.N(bob_z[0, 0] - bob_tilted[0, 0])))
    allowed = signal > 1e-12
    summary = (f"Alice measures her half of an entangled pair either straight or tilted by {angle_deg:g}°. Bob sees "
               f"0 with probability {float(sympy.N(bob_z[0, 0])):.3g} in both cases, so the difference he could read is "
               f"{signal:.3g}. " + ("A signal would exist." if allowed else
               "No information reaches Bob, in the future or the past: entanglement alone cannot carry a bit "
               "(the no-signalling theorem). An idea needs something beyond standard quantum mechanics."))
    return _benchmark(
        "no_signal_qubit",
        "No-signalling check (Ghirardi, Rimini and Weber 1980) for a Bell pair: Bob's reduced state does not depend "
        "on Alice's measurement choice. " + summary,
        {"angle_deg": angle_deg, "bob_p0_straight": float(sympy.N(bob_z[0, 0])),
         "bob_p0_tilted": float(sympy.N(bob_tilted[0, 0])), "signal": signal, "allowed": allowed, "summary": summary,
         "reference": "https://doi.org/10.1007/BF02817189"},
        {"bob_state_is_maximally_mixed": sympy.simplify(bob_tilted - sympy.eye(2) / 2) == sympy.zeros(2, 2),
         "choice_independent": sympy.simplify(bob_z - bob_tilted) == sympy.zeros(2, 2)},
        sympy, "rho_B = Tr_A[sum_k (P_k x I) rho (P_k x I)] = I/2",
    )


# Loopholes against measurements. The no-signalling theorem assumes linear quantum mechanics and the Born rule.
# Breaking either would let entanglement carry a signal (Polchinski 1991 for Weinberg's nonlinear quantum
# mechanics), so a loophole of that kind has to fit under what experiments allow. Figures are quoted from each
# paper's abstract.
NONLINEARITY_MEASUREMENTS = (
    {"experiment": "Optically pumped 201Hg, spin-3/2 ground state", "bound_hz": 3.8e-6,
     "quoted": "||epsilon||/2 pi hbar < 3.8 microHz, 2.0e-27 of the binding energy per nucleon",
     "citation": "Majumder et al. (1990), Physical Review Letters 65, 2931", "doi": "10.1103/PhysRevLett.65.2931"},
    {"experiment": "Hydrogen masers, atomic spins", "bound_hz": 8.9e-6,
     "quoted": "limit of 8.9 microHz on a nonlinear correction to the quantum mechanics of atomic spins",
     "citation": "Walsworth et al. (1990), Physical Review Letters 64, 2599", "doi": "10.1103/PhysRevLett.64.2599"},
    {"experiment": "9Be+ hyperfine transition", "bound_hz": None,
     "quoted": "4e-27 of the binding energy per nucleon",
     "citation": "Bollinger et al. (1989), Physical Review Letters 63, 1031", "doi": "10.1103/PhysRevLett.63.1031"},
    {"experiment": "Freely precessing 21Ne", "bound_hz": None,
     "quoted": "1.6e-26 of the binding energy per nucleon",
     "citation": "Chupp and Hoare (1990), Physical Review Letters 64, 2261", "doi": "10.1103/PhysRevLett.64.2261"},
)
BORN_RULE_MEASUREMENTS = (
    {"experiment": "Stabilised five-path optical interferometer", "bound": 1e-4,
     "quoted": "higher-order interference more than four orders of magnitude smaller than the pairwise interference",
     "citation": "Kauten et al. (2017), New Journal of Physics 19, 033017", "doi": "10.1088/1367-2630/aa5d98"},
    {"experiment": "Three-slit experiment with photons", "bound": 1e-2,
     "quoted": "three-path interference below 1e-2 of the expected two-path interference",
     "citation": "Sinha et al. (2010), Science 329, 418", "doi": "10.1126/science.1190545"},
)


def _nonlinear_qm(sympy, nonlinearity_hz):
    """A Weinberg-type nonlinearity of the given size (as a frequency, |epsilon|/2 pi hbar) against measurements."""
    f, t = sympy.symbols("f t", positive=True)
    bound = min(m["bound_hz"] for m in NONLINEARITY_MEASUREMENTS if m["bound_hz"])
    tightest = next(m for m in NONLINEARITY_MEASUREMENTS if m["bound_hz"] == bound)
    allowed = nonlinearity_hz <= bound
    # A nonlinear energy shift epsilon changes a relative phase at the rate 2*pi*f; an effect of order one radian,
    # enough to read a bit in a few runs, takes t = 1/(2*pi*f). Order of magnitude only.
    one_radian = sympy.solve(sympy.Eq(2 * sympy.pi * f * t, 1), t)[0]
    time_needed = float(one_radian.subs(f, nonlinearity_hz))
    time_at_bound = float(one_radian.subs(f, bound))
    summary = (f"A nonlinearity of {nonlinearity_hz:.3g} Hz is " + (
        f"within what measurements allow (below {bound:.2g} Hz, {tightest['citation']}). The loophole stays open "
        f"only at that size: a nonlinear phase of one radian, enough to read one bit, would take about "
        f"{time_needed:.3g} s of coherent evolution, and at least {time_at_bound:.3g} s even at the bound. "
        "Bounded, not closed: it remains to show how the nonlinear phase would reach the past." if allowed else
        f"{nonlinearity_hz / bound:.3g} times larger than measurements allow ({tightest['citation']}: below "
        f"{bound:.2g} Hz). Ruled out by experiment."))
    return _benchmark(
        "nonlinear_qm",
        "Loophole test: Weinberg-type nonlinear quantum mechanics, which would let entanglement carry a signal "
        "(Polchinski 1991), against precision tests of linearity in atomic spins. " + summary,
        {"nonlinearity_hz": nonlinearity_hz, "bound_hz": bound, "allowed": allowed, "time_for_one_radian_s": time_needed,
         "time_at_bound_s": time_at_bound, "measurements": [dict(m) for m in NONLINEARITY_MEASUREMENTS],
         "summary": summary, "reference": "https://doi.org/" + tightest["doi"]},
        {"bound_is_tightest_frequency": bound == 3.8e-6,
         "phase_rate_matches": abs(time_needed * 2 * math.pi * nonlinearity_hz - 1) < 1e-9},
        sympy, "2*pi*f*t = 1 (one radian of nonlinear phase)",
    )


def _born_rule(sympy, sorkin_kappa):
    """A departure from the Born rule (third-order interference, Sorkin's kappa) against interferometer bounds."""
    kappa, n = sympy.symbols("kappa N", positive=True)
    bound = min(m["bound"] for m in BORN_RULE_MEASUREMENTS)
    tightest = next(m for m in BORN_RULE_MEASUREMENTS if m["bound"] == bound)
    allowed = sorkin_kappa <= bound
    # If a signal shifted a detection probability by about kappa, telling it from noise at one standard deviation
    # takes about 1/kappa^2 runs. Order of magnitude only.
    runs = sympy.solve(sympy.Eq(kappa * sympy.sqrt(n), 1), n)[0]
    runs_needed = float(runs.subs(kappa, sorkin_kappa))
    runs_at_bound = float(runs.subs(kappa, bound))
    summary = (f"Third-order interference of {sorkin_kappa:.3g} of the two-path interference is " + (
        f"within what measurements allow (below {bound:.0e}, {tightest['citation']}). The loophole stays open only "
        f"at that size: if a signal moved a detection probability by about that much, reading one bit would take "
        f"about {runs_needed:.3g} runs, and at least {runs_at_bound:.3g} even at the bound. Bounded, not closed: it "
        "remains to show how such a departure would carry information to the past." if allowed else
        f"{sorkin_kappa / bound:.3g} times larger than measurements allow ({tightest['citation']}: below "
        f"{bound:.0e}). Ruled out by experiment."))
    return _benchmark(
        "born_rule",
        "Loophole test: a departure from the Born rule, measured as third-order (multi-path) interference, against "
        "interferometer bounds. " + summary,
        {"sorkin_kappa": sorkin_kappa, "bound": bound, "allowed": allowed, "runs_per_bit": runs_needed,
         "runs_at_bound": runs_at_bound, "measurements": [dict(m) for m in BORN_RULE_MEASUREMENTS],
         "summary": summary, "reference": "https://doi.org/" + tightest["doi"]},
        {"bound_is_tightest": bound == 1e-4, "runs_scale_as_inverse_square": abs(runs_needed * sorkin_kappa ** 2 - 1) < 1e-6},
        sympy, "kappa*sqrt(N) = 1 (one standard deviation)",
    )


def _wormhole_bit(sympy, throat_radius_m):
    """Can one photon carrying a bit fit through a throat that quantum energy inequalities allow to stay open?"""
    b, hbar, grav, c = sympy.symbols("b hbar G c", positive=True)
    rho = c**4 / (8 * sympy.pi * grav * b**2)
    ratio = sympy.simplify((3 * hbar / (32 * sympy.pi**2 * c**3 * rho)) ** sympy.Rational(1, 4) / (b / c))
    energy = 2 * sympy.pi * hbar * c / (2 * b)           # photon whose wavelength fits the throat diameter 2b
    horizon = 2 * grav * energy / c**4                   # Schwarzschild radius of that energy
    qei_edge = sympy.sqrt(3 * hbar * grav / (4 * sympy.pi * c**3))
    fit_edge = sympy.sqrt(2 * sympy.pi * hbar * grav / c**3)
    values = {hbar: _HBAR, grav: _G, c: _C, b: throat_radius_m}
    ratio_value, energy_j, horizon_m = (float(expr.subs(values)) for expr in (ratio, energy, horizon))
    qei_ok, fits = ratio_value >= SHORT_SAMPLING, horizon_m < throat_radius_m
    feasible = qei_ok and fits
    strict_m, fit_m = float(qei_edge.subs(values)), float(fit_edge.subs(values))
    qei_m = strict_m / SHORT_SAMPLING**2
    note = _planck_note(throat_radius_m)
    below_planck = bool(note)
    window = (f"With a short sampling time (at least 0.01 of the light-crossing time) the throat can stay open below "
              f"{_sci(qei_m)} m, and the photon fits above {_sci(fit_m)} m, so throats between the two pass this "
              "order-of-magnitude argument. Sampling for the whole light-crossing time would close that window "
              f"(open only below {_sci(strict_m)} m). ")
    summary = note + (f"To send one bit through a {_sci(throat_radius_m)} m throat, a photon must fit through it, which takes "
               f"at least {_sci(energy_j)} J. That energy has a Schwarzschild radius of {_sci(horizon_m)} m, "
               + ("smaller than the throat. " if fits else "larger than the throat, so the bit would collapse into a black hole. ")
               + (f"Quantum energy inequalities let the throat stay open if sampled for at most {_sci(ratio_value)} "
                  "of the light-crossing time. " if qei_ok else
                  "Quantum energy inequalities do not let the throat stay open long enough. ")
               + window + "Even then, the throat still needs a source of negative energy, and it sends the bit to "
               "the past only if its mouths have a time offset.")
    feasible = feasible and not below_planck
    return _benchmark(
        "wormhole_bit",
        "One-bit channel through a zero-tidal-force throat: Ford and Roman's bound against the size of a photon that "
        "fits through it. Even an open throat sends the bit to the past only if its mouths have a time offset "
        "(Morris, Thorne and Yurtsever 1988). " + summary,
        {"throat_radius_m": throat_radius_m, "qei_ratio": ratio_value, "carrier_energy_j": energy_j,
         "carrier_horizon_m": horizon_m, "throat_open": qei_ok, "bit_fits": fits, "feasible": feasible,
         "below_planck_length": below_planck, "planck_length_m": _PLANCK_LENGTH, "open_below_m": qei_m,
         "open_below_at_light_crossing_m": strict_m, "fits_above_m": fit_m, "max_sampling_fraction": ratio_value,
         "summary": summary, "reference": "https://doi.org/10.1103/PhysRevLett.61.1446"},
        {"edge_ratio_exact": sympy.simplify(fit_edge**2 / qei_edge**2 - sympy.Rational(8, 3) * sympy.pi**2) == 0,
         "horizon_scales_as_inverse_b": sympy.simplify(sympy.diff(sympy.log(horizon), b) * b + 1) == 0},
        sympy, "open: b < sqrt(3 hbar G/(4 pi c^3))/x^2, x >= 0.01; fits: b > sqrt(2 pi hbar G/c^3)",
    )


def _pctc_bit(sympy, rotation_deg):
    """Lloyd's postselected time loop (P-CTC): a bit enters the loop later and leaves it earlier. A model, simulated."""
    theta = sympy.pi * sympy.Rational(rotation_deg) / 180 if float(rotation_deg).is_integer() else sympy.Float(rotation_deg) * sympy.pi / 180
    rotation = sympy.Matrix([[sympy.cos(theta / 2), -sympy.I * sympy.sin(theta / 2)],
                             [-sympy.I * sympy.sin(theta / 2), sympy.cos(theta / 2)]])
    swap = sympy.Matrix([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    unitary = sympy.kronecker_product(sympy.eye(2), rotation) * swap        # (system, loop)
    # P-CTC: the effective operator on the system is the partial trace of U over the loop qubit.
    effective = sympy.Matrix(2, 2, lambda i, j: sum(unitary[2 * i + k, 2 * j + k] for k in range(2)))
    fidelities, weights = [], []
    for bit in (0, 1):
        ket = sympy.Matrix([1 - bit, bit])
        out = effective * ket
        norm = sympy.simplify((out.H * out)[0])
        fidelities.append(float(sympy.N(sympy.Abs(out[bit]) ** 2 / norm)))
        weights.append(float(sympy.N(norm / 4)))          # teleportation-based simulation keeps 1 run in 4 per unit norm
    fidelity, success = min(fidelities), min(weights)
    summary = (f"In Lloyd's postselected time-loop model, a bit put into the loop later comes out earlier and is read "
               f"correctly with probability {fidelity:.3g} after a {rotation_deg:g}° rotation. A laboratory version "
               f"keeps only the runs where a later measurement succeeds ({success:.3g} of them), and those runs are "
               "chosen after both times have passed. This is a simulation of the model: no information is received "
               "before it is sent.")
    return _benchmark(
        "pctc_bit",
        "Postselected closed timelike curve (Lloyd et al. 2011): effective operator C = Tr_loop[U] for a swap into "
        "the loop and a rotation inside it. " + summary,
        {"rotation_deg": rotation_deg, "bit_fidelity": fidelity, "simulation_success": success,
         "simulated_only": True, "summary": summary, "reference": "https://doi.org/10.1103/PhysRevLett.106.040403"},
        {"effective_is_loop_rotation": sympy.simplify(effective - rotation) == sympy.zeros(2, 2),
         "unitary": sympy.simplify(unitary * unitary.H - sympy.eye(4)) == sympy.zeros(4, 4)},
        sympy, "C = Tr_loop[(I x R) SWAP] = R",
    )


# Formula check: the symbols a model-written formula may use, with dimensions (mass, length, time),
# meaning and a typical value used for the numeric sanity check.
FORMULA_SYMBOLS = {
    "c": ((0, 1, -1), "speed of light", _C),
    "G": ((-1, 3, -2), "gravitational constant", _G),
    "hbar": ((1, 2, -1), "reduced Planck constant", _HBAR),
    "M": ((1, 0, 0), "mass", 1e3), "m": ((1, 0, 0), "mass", 1.0),
    "r": ((0, 1, 0), "distance", 10.0), "b": ((0, 1, 0), "wormhole throat radius", 1.0),
    "L": ((0, 1, 0), "length", 100.0), "a": ((0, 1, 0), "Casimir plate gap", 1e-6),
    "R": ((0, 1, 0), "warp bubble radius", 100.0),
    "v": ((0, 1, -1), "speed", 1e7), "t": ((0, 0, 1), "time", 1.0), "tau": ((0, 0, 1), "duration", 1e-3),
    "E": ((1, 2, -2), "energy", 1.0), "rho": ((1, -1, -2), "energy density", 1.0),
    "omega": ((0, 0, -1), "angular speed", 1.0), "x": ((0, 0, 0), "dimensionless number", 0.5),
}
FORMULA_CONSTANTS = ("c", "G", "hbar")
FORMULA_FUNCTIONS = ("sqrt", "exp", "log", "ln", "sin", "cos", "tanh", "atanh", "pi")
_POSITIVE = frozenset({"M", "m", "r", "b", "L", "a", "R", "t", "tau"})
_MAX_FORMULA_CHARS = 160
_GREEK = {"τ": "tau", "ρ": "rho", "ħ": "hbar", "ℏ": "hbar", "ω": "omega", "π": "pi"}


def validate_formula(formula, extra=()):
    """Accept only 'SYMBOL = expression' made of known symbols, numbers, operators and math functions."""
    import re

    symbols = {**FORMULA_SYMBOLS, **{name: None for name in extra}}

    if not isinstance(formula, str) or not 3 <= len(formula) <= _MAX_FORMULA_CHARS:
        raise ValueError(f"A formula must be 3 to {_MAX_FORMULA_CHARS} characters.")
    formula = formula.replace("^", "**").replace("\u2212", "-").replace("\u00b7", "*").replace("\u00d7", "*")
    for letter, name in _GREEK.items():  # Models often write the letter instead of its name: 2πr -> 2*pi*r.
        formula = re.sub(rf"(?<=[A-Za-z0-9_)]){letter}", f"*{letter}", formula)
        formula = re.sub(rf"{letter}(?=[A-Za-z0-9_(])", f"{letter}*", formula).replace(letter, name)
    tokens = re.findall(r"\s+|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|\*\*|[-+*/()=]|.", formula)
    for token in tokens:
        if token.isspace() or re.fullmatch(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|\*\*|[-+*/()=]", token):
            continue
        if token not in symbols and token not in FORMULA_FUNCTIONS:
            raise ValueError(f"The formula uses '{token[:20]}', which is not an allowed symbol or function.")
    if formula.count("=") != 1:
        raise ValueError("Write the formula as SYMBOL = expression.")
    left, right = (side.strip() for side in formula.split("="))
    if left not in symbols or left in FORMULA_CONSTANTS:
        raise ValueError("The left side must be one quantity symbol, such as tau or rho.")
    if not right:
        raise ValueError("The formula has no right-hand side.")
    return f"{left} = {right}"


def _dimension(sympy, expr):
    """Return (mass, length, time) exponents, or raise ValueError when the units do not combine."""
    if expr.is_Number or expr in (sympy.pi, sympy.E):
        return (0, 0, 0)
    if expr.is_Symbol:
        return (0, 0, 0) if expr.name == "k" else FORMULA_SYMBOLS[expr.name][0]
    if expr.is_Add:
        dims = [_dimension(sympy, term) for term in expr.args]
        if any(dim != dims[0] for dim in dims):
            raise ValueError(f"it adds quantities with different units ({_units(dims[0])} and "
                             f"{_units(next(dim for dim in dims if dim != dims[0]))})")
        return dims[0]
    if expr.is_Mul:
        total = (0, 0, 0)
        for factor in expr.args:
            total = tuple(x + y for x, y in zip(total, _dimension(sympy, factor)))
        return total
    if expr.is_Pow:
        base, power = expr.args
        if _dimension(sympy, power) != (0, 0, 0):
            raise ValueError("an exponent has units")
        base_dim = _dimension(sympy, base)
        if power.is_Number:
            return tuple(sympy.Rational(power) * d for d in base_dim)
        if base_dim != (0, 0, 0):
            raise ValueError("a quantity with units is raised to a non-numeric power")
        return (0, 0, 0)
    if isinstance(expr, sympy.Function):
        for argument in expr.args:
            if _dimension(sympy, argument) != (0, 0, 0):
                raise ValueError(f"{expr.func.__name__}() is applied to a quantity with units")
        return (0, 0, 0)
    raise ValueError("it contains an expression the checker cannot read")


def _units(dim):
    names = ("kg", "m", "s")
    parts = [name if p == 1 else f"{name}^{p}" for name, p in zip(names, dim) if p != 0]
    return " ".join(parts) or "no units"


# The lab's own formulas for quantities that ideas often write down. An idea's formula with the same symbols and
# only a different number in front is compared with these. Exact laws must match exactly (tolerance 1); estimates
# allow a factor of up to ESTIMATE_TOLERANCE either way, since conventions differ (radius or diameter).
ESTIMATE_TOLERANCE = 4
REFERENCE_FORMULAS = (
    ("photon whose wavelength fits a throat of radius b", "E = pi*hbar*c/b", ESTIMATE_TOLERANCE),
    ("Casimir energy density between plates a apart (magnitude)", "rho = pi**2*hbar*c/(720*a**4)", 1),
    ("negative energy density at a zero-tidal throat of radius b", "rho = c**4/(8*pi*G*b**2)", 1),
    ("time quantum energy inequalities let that energy last", "tau = (3*hbar*G*b**2/(4*pi*c**7))**(1/4)",
     ESTIMATE_TOLERANCE),
    ("moving-clock time (special relativity)", "tau = t*sqrt(1 - v**2/c**2)", 1),
    ("clock time in a gravity well (general relativity)", "tau = t*sqrt(1 - 2*G*M/(r*c**2))", 1),
    ("Schwarzschild radius", "r = 2*G*M/c**2", 1),
)


def _reference_factor(sympy, left, expr, allowed):
    """(description, reference, tolerance, factor) when expr equals a lab formula for that quantity up to a number."""
    for description, reference, tolerance in REFERENCE_FORMULAS:
        ref_left, ref_right = (side.strip() for side in reference.split("="))
        if ref_left != left:
            continue
        ref_expr = sympy.parse_expr(ref_right, local_dict=allowed, global_dict={"__builtins__": {}, **allowed})
        if expr.free_symbols != ref_expr.free_symbols:
            continue
        try:
            ratio = sympy.simplify(expr / ref_expr)
            if ratio.free_symbols or not ratio.is_number:
                continue
            factor = abs(complex(ratio.evalf()))
        except Exception:
            continue
        if math.isfinite(factor) and factor > 0:
            return description, reference, tolerance, factor
    return None


def _formula_check(sympy, formula):
    left, right = (side.strip() for side in formula.split("="))
    names = {name: sympy.Symbol(name, positive=name != "x") for name in FORMULA_SYMBOLS}
    functions = {name: getattr(sympy, name) for name in FORMULA_FUNCTIONS}
    allowed = {**names, **functions, "Integer": sympy.Integer, "Float": sympy.Float, "Rational": sympy.Rational,
               "Symbol": sympy.Symbol}
    try:
        expr = sympy.parse_expr(right, local_dict=allowed, global_dict={"__builtins__": {}, **allowed})
    except Exception:  # The token check already limits the input; any parse failure is just an unreadable formula.
        raise ValueError("The formula could not be read as mathematics.") from None
    target = FORMULA_SYMBOLS[left]
    checks, problems, scaling = {}, [], {}
    try:
        dimension = _dimension(sympy, expr)
        checks["units_match"] = tuple(dimension) == target[0]
        if not checks["units_match"]:
            problems.append(f"the right side has units of {_units(dimension)}, but {left} ({target[1]}) "
                            f"needs {_units(target[0])}")
    except ValueError as error:
        checks["units_match"] = False
        problems.append(str(error))
    typical = {names[name]: value for name, (_, _, value) in FORMULA_SYMBOLS.items()}
    try:
        value = complex(expr.subs(typical).evalf())
        checks["finite_and_real"] = math.isfinite(value.real) and abs(value.imag) <= 1e-9 * max(1.0, abs(value.real))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        value, checks["finite_and_real"] = None, False
    if not checks["finite_and_real"]:
        problems.append("it is not a finite real number at typical values")
    elif left in _POSITIVE:
        checks["positive_where_required"] = value.real > 0
        if value.real <= 0:
            problems.append(f"it gives a non-positive {target[1]}")
    if checks["finite_and_real"] and value.real != 0:
        for symbol in sorted(expr.free_symbols, key=lambda s: s.name):
            if symbol.name in FORMULA_CONSTANTS or symbol.name == "x":
                continue
            try:
                slope = sympy.diff(sympy.log(sympy.Abs(expr)), symbol) * symbol
                scaling[symbol.name] = round(float(slope.subs(typical).evalf()), 3)
            except (TypeError, ValueError, ZeroDivisionError):
                continue
    passed = not problems
    scaling_text = ", ".join(f"{name}^{power:g}" for name, power in scaling.items())
    summary = (f"{formula}: units are consistent and it gives a finite value at typical inputs"
               + (f"; {left} scales as {scaling_text}" if scaling_text else "") + ". This does not make it true."
               if passed else f"{formula} is ruled out: " + "; ".join(problems) + ".")
    verdict = "units ok" if passed else "ruled out"
    reference = _reference_factor(sympy, left, expr, allowed) if passed else None
    if reference:
        description, ref_formula, tolerance, factor = reference
        checks["matches_lab_formula"] = 1 / tolerance - 1e-9 <= factor <= tolerance + 1e-9
        size = f"{_sci(factor)} times" if factor >= 1 else f"1/{_sci(1 / factor)} of"
        allowed_text = "an exact law" if tolerance == 1 else f"an estimate, allowed a factor of {tolerance}"
        if checks["matches_lab_formula"]:
            summary += f" It agrees with the lab's formula for the {description} ({ref_formula}; {allowed_text})."
        else:
            verdict = "wrong factor"
            summary = (f"{formula} has the wrong size: it is {size} the lab's formula for the {description} "
                       f"({ref_formula}; {allowed_text}). Units alone cannot catch this.")
    return {
        "name": "formula_check", "status": "pass" if passed else "fail", "detail": summary,
        "data": {"formula": formula, "quantity": target[1], "checks": checks, "scaling": scaling,
                 "typical_value": value.real if value is not None and checks["finite_and_real"] else None,
                 "verdict": verdict, "summary": summary,
                 "reference": ({"description": reference[0], "formula": reference[1], "factor": reference[3]}
                               if reference else None),
                 "symbolic": {"engine": "SymPy", "version": sympy.__version__, "equation": f"{left} = {expr}"}},
    }


def _derivation_check(sympy, claim, reference, limits):
    """Does the claimed formula equal the reference, and does it reduce to the expected forms in given limits?"""
    names = {name: sympy.Symbol(name, positive=name not in ("x", "k")) for name in FORMULA_SYMBOLS}
    names["k"] = sympy.Symbol("k", real=True)
    allowed = {**names, **{name: getattr(sympy, name) for name in FORMULA_FUNCTIONS},
               "Integer": sympy.Integer, "Float": sympy.Float, "Rational": sympy.Rational}

    def parse(formula):
        left, right = (side.strip() for side in formula.split("="))
        try:
            return left, sympy.parse_expr(right, local_dict=allowed, global_dict={"__builtins__": {}, **allowed})
        except Exception:
            raise ValueError("The formula could not be read as mathematics.") from None

    def same(a, b):
        """Symbolic first; if SymPy cannot decide, compare at five random positive points to 12 digits."""
        infinite = (sympy.oo, -sympy.oo, sympy.zoo, sympy.nan)
        if any(sympy.sympify(side).has(*infinite) for side in (a, b)):
            return sympy.sympify(a) == sympy.sympify(b)          # inf - 0 must never count as a match.
        try:
            if sympy.simplify(a - b) == 0:
                return True
        except Exception:
            pass
        import random

        rng = random.Random(7)
        symbols = sorted((a.free_symbols | b.free_symbols), key=lambda s: s.name)
        for _ in range(5):
            point = {s: sympy.Float(rng.uniform(0.11, 0.37)) for s in symbols}
            try:
                va, vb = complex(a.subs(point).evalf(30)), complex(b.subs(point).evalf(30))
            except (TypeError, ValueError, ZeroDivisionError):
                return False
            if abs(va - vb) > 1e-12 * max(1.0, abs(va), abs(vb)):
                return False
        return True

    claim_left, claim_expr = parse(claim)
    checks, notes = {}, []
    if reference:
        ref_left, ref_expr = parse(reference)
        checks["same_quantity"] = claim_left == ref_left
        checks["equivalent"] = checks["same_quantity"] and same(claim_expr, ref_expr)
        if not checks["same_quantity"]:
            notes.append(f"it gives {claim_left}, but the reference gives {ref_left}")
        elif not checks["equivalent"]:
            notes.append("it is not equal to the reference formula")
    for limit in limits or []:
        symbol, value, expected = names[limit["symbol"]], sympy.sympify(limit["to"]), parse(limit["expect"])[1]
        try:
            reduced = sympy.limit(claim_expr, symbol, value) if value in (sympy.oo, -sympy.oo) else claim_expr.subs(symbol, value)
            ok = same(sympy.simplify(reduced), expected)
        except Exception:
            ok = False
        checks[f"limit_{limit['symbol']}_{limit['to']}"] = ok
        if not ok:
            notes.append(f"with {limit['symbol']} = {limit['to']} it does not reduce to {limit['expect']}")
    try:
        units = _dimension(sympy, claim_expr)
        if claim_left in FORMULA_SYMBOLS:
            checks["units_match"] = tuple(units) == FORMULA_SYMBOLS[claim_left][0]
            if not checks["units_match"]:
                notes.append(f"its units are {_units(units)}, not those of {claim_left}")
    except ValueError as error:
        checks["units_match"] = False
        notes.append(str(error))
    passed = all(checks.values())
    summary = (f"{claim}: " + ("follows; every requested check holds." if passed else "does not follow: " + "; ".join(notes) + "."))
    return {"name": "derivation_check", "status": "pass", "detail": summary,
            "data": {"claim": claim, "reference": reference, "checks": checks, "verdict": "follows" if passed else "does not follow",
                     "summary": summary}}


def run_derivation_check(claim, reference=None, limits=()):
    """Check a claimed formula against a reference formula and named limits, in the isolated worker.

    limits: [{"symbol": "v", "to": "0", "expect": "tau = t"}, ...]. Formulas use the same allowlist as formula_check.
    """
    try:
        claim = validate_formula(claim, extra=("k",))
        reference = validate_formula(reference, extra=("k",)) if reference else None
        limits = [{"symbol": str(l["symbol"]), "to": str(l["to"]), "expect": validate_formula(l["expect"], extra=("k",))}
                  for l in (limits or [])]
        if any(l["symbol"] not in FORMULA_SYMBOLS and l["symbol"] != "k" for l in limits) or \
                any(l["to"] not in ("0", "oo", "1") for l in limits):
            raise ValueError("A limit must name an allowed symbol and go to 0, 1 or oo.")
    except (ValueError, KeyError, TypeError) as exc:
        return {**_failed("derivation_check", str(exc)),
                "data": {"claim": str(claim)[:_MAX_FORMULA_CHARS], "verdict": "unreadable", "summary": str(exc)}}
    return _spawn("derivation_check", {"name": "derivation_check", "claim": claim, "reference": reference,
                                       "limits": limits}, timeout=20)


_LIMIT_TEXT = r"^\s*([A-Za-z]+)\s*(?:->|\u2192|to)\s*(0|oo|inf|infinity|\u221e|1)\s*[:,]\s*(.+=.+)$"


def parse_derivation(text):
    """Steps 'SYMBOL = expression' separated by ';' or new lines. Empty for none."""
    import re

    if not isinstance(text, str) or text.casefold().strip(" .") in ("", "none"):
        return []
    return [step.strip() for step in re.split(r"[;\n]", text) if step.strip()]


def parse_limit(text):
    """'v -> 0: tau = t' as {"symbol", "to", "expect"}, or None."""
    import re

    match = re.match(_LIMIT_TEXT, str(text or ""))
    if not match:
        return None
    to = {"inf": "oo", "infinity": "oo", "\u221e": "oo"}.get(match.group(2), match.group(2))
    return {"symbol": match.group(1), "to": to, "expect": match.group(3).strip()}


def _derivation_steps(sympy, formula, steps, limit):
    """Each step has the right units, the derivation starts somewhere other than the answer and ends at the
    formula, and the formula reduces to the stated limit. Whether each step follows from the last is not checked."""
    checks, notes = {"two_or_more_steps": len(steps) >= 2}, []
    if not checks["two_or_more_steps"]:
        notes.append("it needs at least two steps")
    for number, step in enumerate(steps, 1):
        ok = _derivation_check(sympy, step, None, [])["data"]["checks"].get("units_match", False)
        checks[f"step_{number}_units"] = ok
        if not ok:
            notes.append(f"step {number} ({step}) has the wrong units")
    checks["starts_elsewhere"] = not _derivation_check(sympy, steps[0], formula, [])["data"]["checks"].get("equivalent")
    if not checks["starts_elsewhere"]:
        notes.append("the first step is already the final formula, so nothing is derived")
    checks["ends_at_formula"] = bool(_derivation_check(sympy, steps[-1], formula, [])["data"]["checks"].get("equivalent"))
    if not checks["ends_at_formula"]:
        notes.append(f"the last step ({steps[-1]}) is not equal to the idea's formula")
    limit_checks = _derivation_check(sympy, formula, None, [limit])["data"]["checks"]
    checks["limit_holds"] = bool(limit_checks.get(f"limit_{limit['symbol']}_{limit['to']}"))
    if not checks["limit_holds"]:
        notes.append(f"with {limit['symbol']} -> {limit['to']} the formula does not reduce to {limit['expect']}")
    passed = all(checks.values())
    summary = (f"Derivation of {formula}: " + ("every step has the right units, it ends at the formula, and the "
               f"formula reduces to {limit['expect']} as {limit['symbol']} -> {limit['to']}. The logic between "
               "steps is not checked." if passed else "does not hold: " + "; ".join(notes) + "."))
    return {"name": "derivation_steps", "status": "pass", "detail": summary,
            "data": {"formula": formula, "steps": steps, "limit": limit, "checks": checks,
                     "verdict": "follows" if passed else "does not follow", "summary": summary}}


def run_derivation_steps(formula, derivation, limit_text):
    """Check an idea's short derivation and limit in the isolated worker. 'missing' when either is absent."""
    steps, limit = parse_derivation(derivation), parse_limit(limit_text)
    if not steps or limit is None:
        what = "derivation steps" if not steps else "a limit written as 'SYMBOL -> 0: SYMBOL = expression'"
        summary = f"Derivation of {formula}: missing {what}."
        return {"name": "derivation_steps", "status": "pass", "detail": summary,
                "data": {"formula": formula, "verdict": "missing", "summary": summary}}
    try:
        formula = validate_formula(formula)
        steps = [validate_formula(step) for step in steps[:4]]
        limit = {**limit, "expect": validate_formula(limit["expect"])}
        if limit["symbol"] not in FORMULA_SYMBOLS:
            raise ValueError(f"the limit uses '{limit['symbol'][:20]}', which is not an allowed symbol")
    except ValueError as exc:
        summary = f"Derivation of {formula}: does not hold: {exc}"
        return {"name": "derivation_steps", "status": "pass", "detail": summary,
                "data": {"formula": formula, "verdict": "does not follow", "summary": summary}}
    return _spawn("derivation_steps", {"name": "derivation_steps", "formula": formula, "steps": steps,
                                       "limit": limit}, timeout=30)


def tool_digest(tool):
    """Fingerprint of the code and data behind one check. A memory made by a check is retired when this changes."""
    import hashlib
    import inspect

    sources = {"new_physics": (_new_physics_check, CLOCK_EXPERIMENTS, CLOCK_TARGETS),
               "new_physics_past": (_negative_energy_check, CASIMIR_EXPERIMENTS),
               "formula_check": (_formula_check, _dimension, FORMULA_SYMBOLS, _reference_factor, REFERENCE_FORMULAS),
               "derivation_steps": (_derivation_steps, _derivation_check, parse_derivation, parse_limit)}
    if tool in sources:
        parts = sources[tool]
    elif tool in _TOOLS:
        parts = (_TOOLS[tool][0], _TOOLS[tool][3])
    else:
        return None
    text = "".join(inspect.getsource(part) if callable(part) else repr(part) for part in parts)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def run_formula_check(formula):
    """Check a model-written formula for units and sanity in the isolated worker."""
    try:
        formula = validate_formula(formula)
    except ValueError as exc:
        return {**_failed("formula_check", str(exc)),
                "data": {"formula": str(formula)[:_MAX_FORMULA_CHARS], "verdict": "unreadable", "summary": str(exc)}}
    return _spawn("formula_check", {"name": "formula_check", "formula": formula})


# New-physics check: a model proposes a change to the known clock law with a new strength k. The lab
# requires it to reduce to the known law at k = 0, finds the largest k that real measurements allow, and
# asks whether that k still changes clocks noticeably where time travel would happen.
NEW_PHYSICS_SYMBOLS = frozenset({"tau", "t", "v", "c", "G", "M", "r", "hbar", "k"})
KNOWN_CLOCK_LAWS = {
    "speed and gravity": "t*sqrt(1 - 2*G*M/(r*c**2) - v**2/c**2)",
    "speed only (special relativity)": "t*sqrt(1 - v**2/c**2)",
    "gravity only (general relativity)": "t*sqrt(1 - 2*G*M/(r*c**2))",
}
_EARTH_KG = 5.972e24
_SGR_A_KG = 4.1e6 * 1.989e30
_AU_M = 1.495_978_707e11
# Each row compares clock b with clock a. 'rate': the clock-rate ratio is measured to that fraction.
# 'shift': the size of the effect (ratio - 1) is measured to that fraction. Precision is 1 sigma;
# the check allows 2 sigma. Numbers are taken from each paper's own abstract.
CLOCK_EXPERIMENTS = (
    {"key": "botermann2014", "name": "Lithium ions at 0.338c in a storage ring (Ives-Stilwell type)",
     "citation": "Botermann et al. (2014), Physical Review Letters 113, 120405", "doi": "10.1103/PhysRevLett.113.120405",
     "kind": "rate", "precision": 2.3e-9,
     "a": {"v": 0.0, "M": 0.0, "r": 1.0}, "b": {"v": 0.338 * _C, "M": 0.0, "r": 1.0}},
    # Fractional error 2e-3 at 95% confidence on the time-dilation factor, taken as 1e-3 at 1 sigma, so the
    # check's 2-sigma limit is the stated figure. Numbers from the paper's abstract on NASA ADS (bibcode
    # 1977Natur.268..301B), checked 2026-11-27.
    {"key": "bailey1977", "name": "Muons at gamma 29.33 in the CERN Muon Storage Ring",
     "citation": "Bailey et al. (1977), Nature 268, 301", "doi": "10.1038/268301a0",
     "kind": "rate", "precision": 1e-3,
     "a": {"v": 0.0, "M": 0.0, "r": 1.0}, "b": {"v": _C * math.sqrt(1 - 1 / 29.33**2), "M": 0.0, "r": 1.0}},
    {"key": "pound1965", "name": "Gamma rays rising 22.6 m in a tower (Pound-Snider)",
     "citation": "Pound & Snider (1965), Physical Review 140, B788", "doi": "10.1103/PhysRev.140.B788",
     "kind": "shift", "precision": 0.0076,
     "a": {"v": 0.0, "M": _EARTH_KG, "r": 6.371e6}, "b": {"v": 0.0, "M": _EARTH_KG, "r": 6.371e6 + 22.86}},
    {"key": "vessot1980", "name": "Hydrogen maser on a rocket to 10,000 km (Gravity Probe A)",
     "citation": "Vessot et al. (1980), Physical Review Letters 45, 2081", "doi": "10.1103/PhysRevLett.45.2081",
     "kind": "shift", "precision": 7e-5,
     "a": {"v": 0.0, "M": _EARTH_KG, "r": 6.371e6}, "b": {"v": 0.0, "M": _EARTH_KG, "r": 6.371e6 + 1.0e7}},
    {"key": "delva2018", "name": "Clocks on two Galileo satellites in eccentric orbits",
     "citation": "Delva et al. (2018), Physical Review Letters 121, 231101", "doi": "10.1103/PhysRevLett.121.231101",
     "kind": "shift", "precision": 2.48e-5,
     "a": {"v": 0.0, "M": _EARTH_KG, "r": 3.2510e7}, "b": {"v": 0.0, "M": _EARTH_KG, "r": 2.3445e7}},
    {"key": "gravity2018", "name": "Star S2 passing the Milky Way's central black hole at 120 AU",
     "citation": "GRAVITY Collaboration (2018), Astronomy & Astrophysics 615, L15", "doi": "10.1051/0004-6361/201833718",
     "kind": "shift", "precision": math.hypot(0.09, 0.15),
     "a": {"v": 0.0, "M": _SGR_A_KG, "r": 1e22}, "b": {"v": 7.65e6, "M": _SGR_A_KG, "r": 120 * _AU_M}},
)
# Where a working idea would matter for time travel.
CLOCK_TARGETS = (
    {"name": "a ship at 0.99c", "state": {"v": 0.99 * _C, "M": 0.0, "r": 1.0}, "needs": "v"},
    {"name": "an orbit at 3 horizon radii of a 4-million-solar-mass black hole",
     "state": {"v": 0.0, "M": _SGR_A_KG, "r": 3 * 2 * _G * _SGR_A_KG / _C**2}, "needs": "M"},
)
NEW_PHYSICS_MATTERS = 0.01   # The change at the target must be at least 1% to count as useful.


def validate_new_physics(formula):
    formula = validate_formula(formula, extra=("k",))
    left, right = (side.strip() for side in formula.split("="))
    import re

    names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", right)) - set(FORMULA_FUNCTIONS)
    if left != "tau":
        raise ValueError("A new-physics formula must give tau, the time a clock shows, as tau = ...")
    if "k" not in names:
        raise ValueError("A new-physics formula needs a new strength k; k = 0 must give back known physics.")
    if names - NEW_PHYSICS_SYMBOLS:
        raise ValueError("A new-physics formula may use only t v c G M r hbar k and numbers, not "
                         + ", ".join(sorted(names - NEW_PHYSICS_SYMBOLS)) + ".")
    return formula


def _new_physics_check(sympy, formula):
    import mpmath

    mpmath.mp.dps = 60      # Clock shifts as small as 1e-15 need many digits.
    left, right = (side.strip() for side in formula.split("="))
    names = {name: sympy.Symbol(name, positive=name != "k", real=True) for name in NEW_PHYSICS_SYMBOLS}
    allowed = {**names, **{name: getattr(sympy, name) for name in FORMULA_FUNCTIONS},
               "Integer": sympy.Integer, "Float": sympy.Float, "Rational": sympy.Rational}
    try:
        expr = sympy.parse_expr(right, local_dict=allowed, global_dict={"__builtins__": {}, **allowed})
    except Exception:
        raise ValueError("The formula could not be read as mathematics.") from None
    order = [names[name] for name in ("t", "v", "M", "r", "k", "c", "G", "hbar")]
    constants = {"t": 1, "c": _C, "G": _G, "hbar": _HBAR}
    new = sympy.lambdify(order, expr, "mpmath")

    def rate(state, strength):
        value = new(constants["t"], mpmath.mpf(state["v"]), mpmath.mpf(state["M"]), mpmath.mpf(state["r"]),
                    mpmath.mpf(strength), mpmath.mpf(_C), mpmath.mpf(_G), mpmath.mpf(_HBAR))
        value = mpmath.mpmathify(value)
        if isinstance(value, mpmath.mpc):
            if abs(value.imag) > mpmath.mpf(10) ** -40 * max(1, abs(value.real)):
                raise ValueError("not real")
            value = value.real
        if not mpmath.isfinite(value):
            raise ValueError("not finite")
        return value

    def fail(text, data=None):
        summary = f"{formula} is ruled out: {text}"
        return {"name": "new_physics_check", "status": "pass", "detail": summary,
                "data": {"formula": formula, "verdict": "ruled out", "summary": summary, **(data or {})}}

    try:
        units = _dimension(sympy, expr)
    except ValueError as error:
        return fail(f"{error}.", {"units_ok": False})
    if tuple(units) != (0, 0, 1):
        return fail(f"the right side has units of {_units(units)}, but tau is a time. k must be a pure number.",
                    {"units_ok": False})
    # 1. At k = 0 it must be exactly one of the known clock laws.
    samples = ({"v": 0.3 * _C, "M": 2e30, "r": 1e5}, {"v": 0.01 * _C, "M": 6e24, "r": 7e6}, {"v": 0.6 * _C, "M": 1e20, "r": 1e9})
    law_name = None
    for name, text in KNOWN_CLOCK_LAWS.items():
        known = sympy.lambdify(order, sympy.parse_expr(text, local_dict=allowed), "mpmath")
        try:
            if all(abs(rate(s, 0) / known(1, *(mpmath.mpf(s[key]) for key in ("v", "M", "r")), 0, _C, _G, _HBAR) - 1)
                   < mpmath.mpf(10) ** -30 for s in samples):
                law_name = name
                break
        except (ValueError, ZeroDivisionError, TypeError):
            continue
    if law_name is None:
        return fail("with k = 0 it does not give back any known clock law, so it would contradict experiments "
                    "that already confirm relativity. Start from tau = " + KNOWN_CLOCK_LAWS["speed and gravity"] + ".",
                    {"units_ok": True})
    uses_speed, uses_gravity = "speed" in law_name, "gravity" in law_name

    # 2. The largest k every applicable measurement allows (first order in k, 2 sigma).
    rows, bounds = [], []
    for experiment in CLOCK_EXPERIMENTS:
        a, b = experiment["a"], experiment["b"]
        if (b["v"] or a["v"]) and not uses_speed or (b["M"] or a["M"]) and not uses_gravity:
            rows.append({"experiment": experiment["name"], "citation": experiment["citation"], "doi": experiment["doi"],
                         "applies": False})
            continue
        try:
            known_ratio = rate(b, 0) / rate(a, 0)
            ratio = lambda strength: rate(b, strength) / rate(a, strength)
            slope = mpmath.diff(ratio, 0)
        except (ValueError, ZeroDivisionError, TypeError):
            return fail(f"it gives no real clock rate in the {experiment['name']} measurement.")
        allowed_change = 2 * experiment["precision"] * (known_ratio if experiment["kind"] == "rate" else abs(known_ratio - 1))
        bound = float(allowed_change / abs(slope)) if slope else math.inf
        bounds.append(bound)
        rows.append({"experiment": experiment["name"], "citation": experiment["citation"], "doi": experiment["doi"],
                     "applies": True, "precision": experiment["precision"], "k_limit": bound if math.isfinite(bound) else None})
    k_max = min(bounds) if bounds else math.inf
    data = {"formula": formula, "units_ok": True, "known_law": law_name, "experiments": rows,
            "k_max": k_max if math.isfinite(k_max) else None}
    if not math.isfinite(k_max):
        summary = (f"{formula}: none of the lab's {len(CLOCK_EXPERIMENTS)} measurements can see the k term, so the "
                   "lab cannot test it. A testable idea must change clocks somewhere they have been measured.")
        return {"name": "new_physics_check", "status": "pass", "detail": summary,
                "data": {**data, "verdict": "not testable", "summary": summary}}
    # 3. With k as large as allowed, does it still matter where time travel would happen?
    best = None
    for target in CLOCK_TARGETS:
        if target["needs"] == "v" and not uses_speed or target["needs"] == "M" and not uses_gravity:
            continue
        known_value = rate(target["state"], 0)
        for strength in (k_max, -k_max):
            try:
                change = float(abs(rate(target["state"], strength) / known_value - 1))
                backward = rate(target["state"], strength) <= 0
            except (ValueError, ZeroDivisionError, TypeError):
                change, backward = math.inf, False
            if best is None or change > best[1]:
                best = (target["name"], change, strength, backward)
    tightest = min((row for row in rows if row.get("k_limit") is not None), key=lambda row: row["k_limit"])
    data.update(target=best[0], change_at_target=best[1] if math.isfinite(best[1]) else None,
                tightest=tightest["experiment"])
    limit_text = (f"Real measurements allow |k| up to {_sci(k_max)} (tightest: {tightest['experiment']}, "
                  f"{tightest['citation']}).")
    if best[1] < NEW_PHYSICS_MATTERS:
        summary = (f"{formula} is ruled out as a way to travel in time: {limit_text} With k that small it changes "
                   f"clocks at {best[0]} by only {_sci(best[1])}, too little to matter, or it would already have been seen.")
        return {"name": "new_physics_check", "status": "pass", "detail": summary,
                "data": {**data, "verdict": "ruled out", "summary": summary}}
    effect = "would make clocks stop or run backward" if best[3] else (
        f"would change clocks by {_sci(best[1] * 100)}%" if math.isfinite(best[1]) else "would break the clock law")
    prediction = f"At {best[0]}, with k = {_sci(best[2])}, it {effect} compared with Einstein's prediction."
    fastest = max(max(e["a"]["v"], e["b"]["v"]) for e in CLOCK_EXPERIMENTS)
    target = next(t for t in CLOCK_TARGETS if t["name"] == best[0])
    caution = (f" Caution: the fastest clock in the table moved at {fastest / _C:.5g}c, slower than this target; faster "
               "measurements may rule this out." if target["state"]["v"] > fastest else "")
    summary = (f"{formula} survives the lab's measurement table: {limit_text} {prediction} "
               "This is a testable prediction, not a discovery: other experiments may still rule it out." + caution)
    return {"name": "new_physics_check", "status": "pass", "detail": summary,
            "data": {**data, "verdict": "passes", "prediction": prediction, "summary": summary}}


def run_new_physics_check(formula):
    """Check a proposed change to the clock law against real measurements in the isolated worker."""
    try:
        formula = validate_new_physics(formula)
    except ValueError as exc:
        return {**_failed("new_physics_check", str(exc)),
                "data": {"formula": str(formula)[:_MAX_FORMULA_CHARS], "verdict": "unreadable", "summary": str(exc)}}
    return _spawn("new_physics_check", {"name": "new_physics_check", "formula": formula}, timeout=20)


# Past-direction new physics: a model proposes a change to the Casimir energy law, the one source of negative
# energy that has been measured, with a new strength k. The lab finds the largest k that Casimir-force
# measurements allow and asks whether plates at least one atom apart could then supply the negative energy
# density a wormhole throat wide enough for a person needs.
NEGATIVE_ENERGY_SYMBOLS = frozenset({"rho", "a", "hbar", "c", "G", "k"})
KNOWN_CASIMIR_LAW = "-pi**2*hbar*c/(720*a**4)"
# 'force': sphere-plate force, proportional to the energy per plate area rho*a. 'pressure': parallel plates,
# -d(rho*a)/da. 'gaps' are where the stated agreement with theory applies, from each paper's abstract
# (Lamoreaux's range is from its title). The check allows twice the stated figure.
CASIMIR_EXPERIMENTS = (
    {"key": "lamoreaux1997", "name": "Torsion pendulum, gaps of 0.6 to 6 micrometres",
     "citation": "Lamoreaux (1997), Physical Review Letters 78, 5", "doi": "10.1103/PhysRevLett.78.5",
     "kind": "force", "precision": 0.05, "gaps": (0.6e-6, 6e-6)},
    {"key": "mohideen1998", "name": "Sphere and plate in an atomic force microscope, 0.1 micrometre gap",
     "citation": "Mohideen & Roy (1998), Physical Review Letters 81, 4549", "doi": "10.1103/PhysRevLett.81.4549",
     "kind": "force", "precision": 0.01, "gaps": (0.1e-6,)},
    {"key": "bressi2002", "name": "Parallel metal plates, gaps of 0.5 to 3 micrometres",
     "citation": "Bressi et al. (2002), Physical Review Letters 88, 041804", "doi": "10.1103/PhysRevLett.88.041804",
     "kind": "pressure", "precision": 0.15, "gaps": (0.5e-6, 3e-6)},
)
WORMHOLE_TARGET_M = 1.0        # A throat a person could pass through.


def validate_negative_energy(formula):
    formula = validate_formula(formula, extra=("k",))
    left, right = (side.strip() for side in formula.split("="))
    import re

    names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", right)) - set(FORMULA_FUNCTIONS)
    if left != "rho":
        raise ValueError("A past-direction new-physics formula must give rho, the energy density between Casimir "
                         "plates, as rho = ...")
    if "k" not in names:
        raise ValueError("A new-physics formula needs a new strength k; k = 0 must give back known physics.")
    if names - NEGATIVE_ENERGY_SYMBOLS:
        raise ValueError("A past-direction new-physics formula may use only a hbar c G k and numbers, not "
                         + ", ".join(sorted(names - NEGATIVE_ENERGY_SYMBOLS)) + ".")
    return formula


def _big(value):
    """Short text for a number that may be far outside the float range."""
    import mpmath

    return mpmath.nstr(mpmath.mpf(value), 3, min_fixed=-4, max_fixed=5).replace("e+", "e")


def _negative_energy_check(sympy, formula):
    import mpmath

    mpmath.mp.dps = 60
    right = formula.split("=", 1)[1].strip()
    names = {name: sympy.Symbol(name, positive=name != "k", real=True) for name in NEGATIVE_ENERGY_SYMBOLS}
    allowed = {**names, **{name: getattr(sympy, name) for name in FORMULA_FUNCTIONS},
               "Integer": sympy.Integer, "Float": sympy.Float, "Rational": sympy.Rational}
    try:
        expr = sympy.parse_expr(right, local_dict=allowed, global_dict={"__builtins__": {}, **allowed})
    except Exception:
        raise ValueError("The formula could not be read as mathematics.") from None
    gap = names["a"]
    order = [gap, names["k"], names["c"], names["G"], names["hbar"]]
    known_expr = sympy.parse_expr(KNOWN_CASIMIR_LAW, local_dict=allowed)
    laws = {"density": (expr, known_expr), "force": (expr * gap, known_expr * gap),
            "pressure": (-sympy.diff(expr * gap, gap), -sympy.diff(known_expr * gap, gap))}
    # Exact first-order change d(ln Q)/dk at k = 0: terms such as (l_P/a)^12 are far below numerical steps.
    slopes = {kind: sympy.lambdify(order, sympy.diff(pair[0], names["k"]).subs(names["k"], 0) / pair[1], "mpmath")
              for kind, pair in laws.items()}
    laws = {kind: tuple(sympy.lambdify(order, e, "mpmath") for e in pair) for kind, pair in laws.items()}

    def value(kind, at, strength, known=False):
        result = mpmath.mpmathify(laws[kind][1 if known else 0](
            mpmath.mpf(at), mpmath.mpf(strength), mpmath.mpf(_C), mpmath.mpf(_G), mpmath.mpf(_HBAR)))
        if isinstance(result, mpmath.mpc):
            if abs(result.imag) > mpmath.mpf(10) ** -40 * max(1, abs(result.real)):
                raise ValueError("not real")
            result = result.real
        if not mpmath.isfinite(result):
            raise ValueError("not finite")
        return result

    def outcome(verdict, summary, data):
        return {"name": "negative_energy_check", "status": "pass", "detail": summary,
                "data": {"formula": formula, "direction": "past", **data, "verdict": verdict, "summary": summary}}

    def fail(text, data=None):
        return outcome("ruled out", f"{formula} is ruled out: {text}", data or {})

    try:
        units = _dimension(sympy, expr)
    except ValueError as error:
        return fail(f"{error}.", {"units_ok": False})
    if tuple(units) != (1, -1, -2):
        return fail(f"the right side has units of {_units(units)}, but rho is an energy density (kg m^-1 s^-2). "
                    "k must be a pure number.", {"units_ok": False})
    # 1. At k = 0 it must be exactly the measured Casimir law.
    try:
        same = all(abs(value("density", g, 0) / value("density", g, 0, known=True) - 1) < mpmath.mpf(10) ** -30
                   for g in (1e-8, 3e-7, 2e-6))
    except (ValueError, ZeroDivisionError, TypeError):
        same = False
    if not same:
        return fail("with k = 0 it does not give back the Casimir law rho = " + KNOWN_CASIMIR_LAW + ", which "
                    "experiments confirm. Start from that law and add one term with strength k.", {"units_ok": True})
    # 2. The largest k every measurement allows (first order in k, twice the stated precision).
    rows, bounds = [], []
    for experiment in CASIMIR_EXPERIMENTS:
        limits = []
        for at in experiment["gaps"]:
            try:
                value(experiment["kind"], at, 0)
                slope = mpmath.mpmathify(slopes[experiment["kind"]](
                    mpmath.mpf(at), 0, mpmath.mpf(_C), mpmath.mpf(_G), mpmath.mpf(_HBAR)))
                slope = abs(slope) if mpmath.isfinite(abs(slope)) else None
                if slope is None:
                    raise ValueError("not finite")
            except (ValueError, ZeroDivisionError, TypeError):
                return fail(f"it gives no real Casimir {experiment['kind']} at the {_sci(at)} m gap of "
                            f"{experiment['citation']}.", {"units_ok": True})
            if slope:
                limits.append(2 * experiment["precision"] / abs(slope))
        bound = min(limits) if limits else None
        if bound is not None:
            bounds.append((bound, experiment))
        rows.append({"experiment": experiment["name"], "citation": experiment["citation"], "doi": experiment["doi"],
                     "applies": True, "precision": experiment["precision"],
                     "k_limit": None if bound is None else (float(bound) if bound < 1e300 else _big(bound))})
    data = {"units_ok": True, "known_law": "Casimir energy between ideal plates", "experiments": rows}
    if not bounds:
        summary = (f"{formula}: none of the lab's {len(CASIMIR_EXPERIMENTS)} Casimir measurements can see the k "
                   "term, so the lab cannot test it. A testable idea must change the Casimir force where it has been "
                   "measured.")
        return outcome("not testable", summary, {**data, "k_max": None})
    k_max, tightest = min(bounds, key=lambda pair: pair[0])
    limit_text = (f"Casimir measurements allow |k| up to {_big(k_max)} (tightest: {tightest['name']}, "
                  f"{tightest['citation']}).")
    # 3. With k as large as allowed, can plates at least one atom apart power a throat a person fits through?
    gaps = [_ATOMIC_SPACING_M * 10 ** (i / 10) for i in range(41)]       # One atom (0.1 nm) to 1 micrometre.
    best = None
    for strength in (k_max, -k_max):
        for at in gaps:
            try:
                rho = value("density", at, strength)
            except (ValueError, ZeroDivisionError, TypeError):
                continue
            if rho < 0 and (best is None or rho < best[0]):
                best = (rho, at, strength)
    needed = lambda throat: mpmath.mpf(_C) ** 4 / (8 * mpmath.pi * mpmath.mpf(_G) * throat ** 2)
    smallest = lambda rho: mpmath.sqrt(mpmath.mpf(_C) ** 4 / (8 * mpmath.pi * mpmath.mpf(_G) * abs(rho)))
    known_throat = smallest(value("density", _ATOMIC_SPACING_M, 0))
    data.update(k_max=float(k_max) if k_max < 1e300 else None, k_max_text=_big(k_max), tightest=tightest["name"],
                known_smallest_throat_m=float(known_throat), target_throat_m=WORMHOLE_TARGET_M)
    if best is None:
        return outcome("ruled out", f"{formula} is ruled out as a way to open a wormhole: {limit_text} With k that "
                       "large the energy between the plates is never negative.", data)
    throat = smallest(best[0])
    data.update(best_gap_m=best[1], smallest_throat_m=float(throat),
                energy_vs_known=_big(best[0] / value("density", best[1], 0, known=True)))
    if throat > WORMHOLE_TARGET_M:
        summary = (f"{formula} is ruled out as a way to open a wormhole: {limit_text} With k that large, plates at "
                   f"least one atom apart give at most {_big(-best[0])} J/m³ of negative energy. The smallest throat "
                   f"that could hold open is {_big(throat)} m across (known physics: {_big(known_throat)} m); a person "
                   f"needs about {WORMHOLE_TARGET_M:g} m, which takes {_big(needed(WORMHOLE_TARGET_M))} J/m³.")
        return outcome("ruled out", summary, data)
    prediction = (f"At a {_sci(best[1])} m gap, with k = {_big(best[2])}, the negative energy would be "
                  f"{data['energy_vs_known']} times the known Casimir value, enough for a throat {_big(throat)} m across.")
    smallest_gap = min(min(e["gaps"]) for e in CASIMIR_EXPERIMENTS)
    summary = (f"{formula} survives the lab's Casimir measurements: {limit_text} {prediction} This is a testable "
               "prediction, not a discovery: other experiments may still rule it out. Caution: the closest gap in the "
               f"table is {_sci(smallest_gap * 1e6)} micrometres; Casimir forces at smaller gaps are not in the table "
               "and may rule this out. The check tests only the energy supply: shaping it into a throat, quantum "
               "energy inequalities and the throat's stability are separate unsolved problems.")
    return outcome("passes", summary, {**data, "prediction": prediction})


def run_negative_energy_check(formula):
    """Check a proposed change to the Casimir law against real measurements in the isolated worker."""
    try:
        formula = validate_negative_energy(formula)
    except ValueError as exc:
        return {**_failed("negative_energy_check", str(exc)),
                "data": {"formula": str(formula)[:_MAX_FORMULA_CHARS], "verdict": "unreadable", "summary": str(exc)}}
    return _spawn("negative_energy_check", {"name": "negative_energy_check", "formula": formula}, timeout=20)


def _field(label, unit, *, min_value, max_value, step, default):
    return {"label": label, "unit": unit, "min": min_value, "max": max_value, "step": step, "default": default}


_DURATION_FIELD = _field("Comparison duration", "s", min_value=0, max_value=_MAX_DURATION_S, step=1, default=_DAY_S)

_TOOLS = {
    "gravity_clock": (_gravity_clock, "Gravity and clock rates",
                      "Compare two stationary clocks at different heights near Earth's surface.", {
        "height_m": _field("Height difference", "m", min_value=-10_000, max_value=10_000, step=1, default=10),
        "duration_s": _DURATION_FIELD,
    }),
    "velocity_clock": (_velocity_clock, "Speed and clock rates",
                       "Compare a clock moving at constant speed with one at rest in the reference frame.", {
        "speed_fraction": _field("Speed", "c", min_value=0, max_value=math.nextafter(1.0, 0.0), step=0.001, default=0.6),
        "duration_s": _DURATION_FIELD,
    }),
    "causality_check": (_causality_check, "Flat-spacetime causality",
                        "Classify the separation of two events one light-second apart.", {
        "margin_s": _field("Arrival margin", "s", min_value=-1e6, max_value=1e6, step=0.01, default=0),
    }),
    "round_trip_clock": (_round_trip_clock, "Round-trip clock comparison",
                         "Compare elapsed time on Earth and for a traveler after an idealized round trip.", {
        "distance_ly": _field("One-way distance", "ly", min_value=0.01, max_value=1e6, step=0.01, default=1),
        "speed_fraction": _field("Cruise speed", "c", min_value=0.001, max_value=0.999, step=0.001, default=0.8),
    }),
    "orbit_clock": (_orbit_clock, "Orbital clock offset",
                    "Compare a clock in a circular Earth orbit with a static surface clock.", {
        "altitude_km": _field("Orbital altitude", "km", min_value=100, max_value=100_000, step=1, default=20_200),
        "duration_days": _field("Comparison duration", "days", min_value=0, max_value=3_650, step=0.01, default=1),
    }),
    "target_clock_offset": (_target_clock_offset, "Speed for a target clock lag",
                            "Find a constant speed up to 0.999999c that produces the requested clock lag.", {
        "target_lag_s": _field("Target clock lag", "s", min_value=0, max_value=_MAX_DURATION_S, step=0.000001, default=4),
        "duration_s": _field("Reference-frame duration", "s", min_value=1, max_value=_MAX_DURATION_S, step=0.01, default=20),
    }),
    "eccentric_orbit_clock": (_eccentric_orbit_clock, "Clock offset in an elliptical orbit",
                             "Compare a satellite clock with a static surface clock over one Earth orbit. "
                             "Enter equal altitudes for a circular orbit.", {
        "perigee_km": _field("Closest altitude", "km", min_value=100, max_value=100_000, step=0.1, default=400),
        "apogee_km": _field("Farthest altitude", "km", min_value=100, max_value=100_000, step=0.1, default=12_000),
    }),
    "wormhole_qei": (_wormhole_qei, "Wormhole vs. the quantum energy limit",
                     "Can a wormhole throat of this size stay open under quantum energy inequalities? Order of magnitude.", {
        "throat_radius_m": _field("Throat radius", "m", min_value=1e-36, max_value=1e26, step=0, default=1),
    }),
    "casimir_throat": (_casimir_throat, "Casimir plates for a wormhole",
                       "How close would Casimir plates have to be to supply a throat's negative energy density?", {
        "throat_radius_m": _field("Throat radius", "m", min_value=1e-36, max_value=1e26, step=0, default=1),
    }),
    "ctc_qubit": (_ctc_qubit, "Time-loop paradox for one qubit",
                  "Is there a consistent history when a qubit is rotated and sent into its own past? (Deutsch model)", {
        "rotation_deg": _field("Rotation in the loop", "degrees", min_value=0, max_value=360, step=1, default=180),
    }),
    "no_signal_qubit": (_no_signal_qubit, "One bit through entanglement",
                        "Can Alice's choice of measurement change what Bob sees? (no-signalling theorem)", {
        "angle_deg": _field("Tilt of Alice's measurement", "degrees", min_value=0, max_value=180, step=1, default=45),
    }),
    "nonlinear_qm": (_nonlinear_qm, "Loophole: nonlinear quantum mechanics",
                     "Is a nonlinearity of this size, which would let entanglement signal, allowed by experiments?", {
        "nonlinearity_hz": _field("Nonlinearity |epsilon|/2 pi hbar", "Hz", min_value=1e-12, max_value=1e3, step=0,
                                  default=1e-6),
    }),
    "born_rule": (_born_rule, "Loophole: a departure from the Born rule",
                  "Is third-order interference of this size, a departure from the Born rule, allowed by experiments?", {
        "sorkin_kappa": _field("Third-order interference kappa", "", min_value=1e-9, max_value=1, step=0, default=1e-3),
    }),
    "wormhole_bit": (_wormhole_bit, "One bit through a wormhole",
                     "Can a photon carrying one bit pass through a throat that is allowed to stay open?", {
        "throat_radius_m": _field("Throat radius", "m", min_value=1e-36, max_value=1e26, step=0, default=1e-35),
    }),
    "pctc_bit": (_pctc_bit, "One bit around a postselected time loop",
                 "What does Lloyd's postselected time-loop model predict for one bit, and what does a simulation show?", {
        "rotation_deg": _field("Rotation in the loop", "degrees", min_value=0, max_value=360, step=1, default=0),
    }),
    "gott_strings": (_gott_strings, "Cosmic-string time machine",
                     "How fast must two cosmic strings pass each other to make a time loop, and can they be built?", {
        "string_tension": _field("String tension G*mu/c^2", "", min_value=1e-12, max_value=0.12, step=0, default=1e-7),
    }),
    "kerr_ctc": (_kerr_ctc, "Time loops inside a spinning black hole",
                 "Where are the closed timelike curves inside a spinning black hole, and can anything reach them?", {
        "spin": _field("Spin a*", "", min_value=0.01, max_value=0.999, step=0, default=0.9),
    }),
    "time_machine_horizon": (_time_machine_horizon, "When a wormhole becomes a time machine",
                             "How long must a wormhole mouth travel to make a time machine, and what happens then?", {
        "mouth_speed_c": _field("Mouth speed", "c", min_value=1e-6, max_value=0.999999, step=0, default=0.5),
    }),
    "time_jump_energy": (_time_jump_energy, "Energy for a trip to the future",
                         "How much energy does it take to reach a speed where time slows, and how far into the future does it take you?", {
        "speed_fraction": _field("Cruise speed", "c", min_value=0.001, max_value=0.999999, step=0, default=0.99),
        "ship_mass_t": _field("Ship mass", "t", min_value=0.001, max_value=1e9, step=0, default=1),
    }),
    "relativistic_rocket": (_relativistic_rocket, "Fuel for a relativistic rocket",
                            "How much fuel does a round trip at near light speed need for a given engine?", {
        "speed_fraction": _field("Cruise speed", "c", min_value=0.001, max_value=0.999999, step=0, default=0.9),
        "exhaust_fraction": _field("Exhaust speed", "c", min_value=0.001, max_value=1, step=0, default=0.1),
    }),
    "light_sail": (_light_sail, "Laser light sail",
                   "How fast does a laser push a light sail, and could a person ride it?", {
        "laser_power_gw": _field("Laser power", "GW", min_value=0.001, max_value=1e6, step=0, default=100),
        "sail_mass_g": _field("Sail and payload mass", "g", min_value=0.001, max_value=1e9, step=0, default=1),
        "speed_fraction": _field("Target speed", "c", min_value=0.001, max_value=0.3, step=0, default=0.2),
    }),
    "black_hole_time": (_black_hole_time, "Time near a black hole",
                        "How much does an orbit near a black hole slow time, and could a person survive it?", {
        "bh_mass_solar": _field("Black hole mass", "solar masses", min_value=1, max_value=1e11, step=0, default=4.3e6),
        "radius_rs": _field("Orbit radius", "event-horizon radii", min_value=1.51, max_value=1e6, step=0, default=3),
    }),
    "warp_wall_qei": (_warp_wall_qei, "Warp bubble wall and energy",
                      "How thin must an Alcubierre bubble wall be, and how much negative energy would it need?", {
        "bubble_speed_c": _field("Bubble speed", "c", min_value=0.001, max_value=1e6, step=0, default=1),
    }),
}


def tool_catalog():
    """Return the allowlisted tools and the numerical inputs their forms accept."""
    return [
        {
            "id": tool_id,
            "name": name,
            "description": description,
            "fields": [{"key": key, **field} for key, field in fields.items()],
        }
        for tool_id, (_, name, description, fields) in _TOOLS.items()
    ]


def validate_experiment(name, args):
    """Validate numerical input and fill in omitted fields with their defaults."""
    if not isinstance(name, str) or name not in _TOOLS:
        raise ValueError("Unknown experiment.")
    _, _, _, specification = _TOOLS[name]
    if not isinstance(args, dict) or args.keys() - specification.keys():
        raise ValueError("Unexpected experiment parameters.")
    values = {}
    for key, field in specification.items():
        value = args.get(key, field["default"])
        if type(value) not in (float, int) or not field["min"] <= value <= field["max"]:
            raise ValueError(f"Invalid {key}. Supply a finite number within the experiment's range.")
        values[key] = value
    if name == "eccentric_orbit_clock" and values["apogee_km"] < values["perigee_km"]:
        raise ValueError("Apogee altitude must be at least the perigee altitude.")
    return values


def console_python():
    executable = Path(sys.executable)
    console = executable.with_name("python.exe")
    return str(console if executable.name.casefold() == "pythonw.exe" and console.is_file() else executable)


def run_experiment(name: str, args: dict) -> dict:
    """Run one allowlisted calculation with validated numerical inputs."""
    try:
        values = validate_experiment(name, args)
    except ValueError as exc:
        return _failed(name, str(exc))

    return _spawn(name, {"name": name, "args": values}, scipy=name in _SCIPY_TOOLS)


def _spawn(name, payload, *, scipy=False, timeout=_TIMEOUT_S):
    """Run one payload in the isolated worker process and return its checked result."""
    script = Path(__file__).resolve()
    runtime = script.parent / "runtime"
    payload = json.dumps(payload, allow_nan=False).encode("ascii")
    try:
        runtime.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="experiment-", dir=runtime) as cwd:
            environment = {
                "TEMP": cwd, "TMP": cwd, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
            }
            if os.name == "nt":
                paths = ("SystemRoot", "APPDATA", "USERPROFILE") if scipy else ("SystemRoot",)
                environment.update({key: os.environ[key] for key in paths if key in os.environ})
            process = subprocess.run(
                [console_python(), "-I", "-S", "-B", str(script)],
                input=payload,
                capture_output=True,
                cwd=cwd,
                env=environment,
                timeout=timeout,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                shell=False,
                close_fds=True,
                check=True,
            )
        result = json.loads(process.stdout)
    except subprocess.TimeoutExpired:
        return _failed(name, "The experiment timed out.")
    except (OSError, subprocess.CalledProcessError, ValueError, RecursionError):
        return _failed(name, "The isolated calculation could not return a result.")

    if (isinstance(result, dict) and result.get("name") == name
            and result.get("status") in ("pass", "fail") and isinstance(result.get("detail"), str)):
        return result
    return _failed(name, "The isolated calculation returned an invalid result.")


def _deny_worker_network(event, args):
    if event.startswith("socket."):
        raise PermissionError("Network access is disabled in the experiment worker.")


def _dependency_directories():
    folder = Path(__file__).resolve().parent
    dependency_dirs = [folder / "lab-deps"]
    if folder.parent.name == "outputs":
        dependency_dirs.append(folder.parent.parent / "work" / "lab-deps")
    return dependency_dirs


def _add_dependency_path(directories, packages):
    for directory in directories:
        if all((directory / name / "__init__.py").is_file() for name in packages):
            # Append the directory directly to skip .pth processing under -I -S.
            sys.path.append(str(directory))
            return
    raise ImportError("Lab dependency directory not found")


def _load_sympy():
    _add_dependency_path(_dependency_directories(), ("sympy", "mpmath"))
    import sympy

    return sympy


def _load_scipy():
    directories = [*_dependency_directories(), Path(site.getusersitepackages())]
    _add_dependency_path(directories, ("scipy", "numpy"))
    import scipy

    return scipy


def _worker():
    sys.addaudithook(_deny_worker_network)
    raw = sys.stdin.buffer.read(_MAX_INPUT_BYTES + 1)
    if len(raw) > _MAX_INPUT_BYTES:
        result = _failed("", "The experiment input is too large.")
    else:
        name = ""
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object.")
            name = payload.get("name")
            if name == "formula_check":
                result = _formula_check(_load_sympy(), validate_formula(payload.get("formula")))
            elif name == "new_physics_check":
                result = _new_physics_check(_load_sympy(), validate_new_physics(payload.get("formula")))
            elif name == "derivation_check":
                result = _derivation_check(_load_sympy(), payload.get("claim"), payload.get("reference"),
                                           payload.get("limits") or [])
            elif name == "derivation_steps":
                result = _derivation_steps(_load_sympy(), validate_formula(payload.get("formula")),
                                           [validate_formula(step) for step in payload.get("steps") or []][:4],
                                           payload.get("limit"))
            elif name == "negative_energy_check":
                result = _negative_energy_check(_load_sympy(), validate_negative_energy(payload.get("formula")))
            else:
                values = validate_experiment(name, payload.get("args"))
                calculate, _, _, _ = _TOOLS[name]
                engine = _load_scipy() if name in _SCIPY_TOOLS else _load_sympy()
                result = calculate(engine, **values)
        except ImportError:
            libraries = "SciPy or NumPy" if name in _SCIPY_TOOLS else "SymPy or mpmath"
            result = _failed(name, f"The lab's {libraries} dependency is unavailable.")
        except (ValueError, RuntimeError) as exc:
            result = _failed(name, str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    _worker()

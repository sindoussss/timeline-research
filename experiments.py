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
    allowed = ratio_value >= 1
    summary = (f"A {_sci(throat_radius_m)} m throat needs negative energy density {_sci(rho_value)} J/m³. "
               f"Quantum energy inequalities let that last about {_sci(tau_value)} s, "
               f"{_sci(ratio_value)} times the light-crossing time. "
               + ("The bound is satisfied." if allowed else "The bound is violated: the throat cannot stay open.")
               + f" Only throats below {_sci(boundary_m)} m ({_sci(boundary_m / _PLANCK_LENGTH)} Planck lengths) pass.")
    return _benchmark(
        "wormhole_qei",
        "Order-of-magnitude feasibility check (Ford and Roman 1996) for a zero-tidal-force Morris–Thorne throat, "
        "using the flat-spacetime quantum energy inequality for a massless scalar field. " + summary,
        {"throat_radius_m": throat_radius_m, "energy_density_j_m3": rho_value, "max_duration_s": tau_value,
         "crossing_time_s": throat_radius_m / _C, "ratio": ratio_value, "allowed": allowed,
         "boundary_radius_m": boundary_m, "summary": summary,
         "reference": "https://doi.org/10.1103/PhysRevD.53.5496"},
        {"ratio_scales_as_inverse_root_b": sympy.simplify(sympy.diff(sympy.log(ratio), b) * b + sympy.Rational(1, 2)) == 0,
         "boundary_is_planck_scale": sympy.simplify(boundary - sympy.sqrt(3 * hbar * grav / (4 * sympy.pi * c**3))) == 0},
        sympy, f"tau/(b/c) = {ratio}",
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
    feasible = gap_m >= _ATOMIC_SPACING_M
    summary = (f"Casimir plates would need a gap of {_sci(gap_m)} m to match the negative energy density of a "
               f"{_sci(throat_radius_m)} m throat, {_sci(gap_m / _ATOMIC_SPACING_M)} times an atomic spacing. "
               + ("That gap is physically possible." if feasible else "That is closer than atoms allow.")
               + f" Throats above {_sci(smallest_throat)} m need gaps of at least one atom, but the exotic mass "
               f"scale b·c²/2G grows with size ({_sci(mass_scale_kg)} kg here).")
    return _benchmark(
        "casimir_throat",
        "Order-of-magnitude comparison of ideal parallel-plate Casimir energy density with the negative energy "
        "density at a zero-tidal-force throat. " + summary,
        {"throat_radius_m": throat_radius_m, "plate_gap_m": gap_m, "feasible": feasible,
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
    return {
        "name": "formula_check", "status": "pass" if passed else "fail", "detail": summary,
        "data": {"formula": formula, "quantity": target[1], "checks": checks, "scaling": scaling,
                 "typical_value": value.real if value is not None and checks["finite_and_real"] else None,
                 "verdict": "units ok" if passed else "ruled out", "summary": summary,
                 "symbolic": {"engine": "SymPy", "version": sympy.__version__, "equation": f"{left} = {expr}"}},
    }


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

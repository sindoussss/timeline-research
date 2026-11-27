"""Static figures for saved physics checks, rendered in an isolated CPU process."""

import json
import math
import os
import site
import subprocess
import sys
import tempfile
from pathlib import Path


PNG_HEADER = b"\x89PNG\r\n\x1a\n"
_MAX_RENDER_INPUT_BYTES = 8_192
INK = "#20292a"
PAPER = "#f9faf7"
INDIGO = "#29478e"
TEAL = "#196c66"
RUST = "#9c4a36"
C = 299_792_458
_ORBIT_COMPONENTS = (
    ("Gravitational gain", "gravitational_us", TEAL),
    ("Kinematic loss", "kinematic_us", RUST),
    ("Net offset", "net_us", INDIGO),
)


def plot_spec(name, data):
    if not isinstance(data, dict):
        return None

    def finite(key):
        value = data.get(key)
        return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max

    duration = data.get("duration_s")
    valid_duration = finite("duration_s") and 0 < duration <= 1e12
    if name == "gravity_clock" and valid_duration and finite("height_m") and abs(data["height_m"]) <= 10_000 and finite("delta_ps"):
        return {
            "title": "Clock offset versus height",
            "caption": f"Prediction near Earth using constant gravity. Over {duration:g} s, the check at {data['height_m']:g} m yields {data['delta_ps']:+.3f} ps.",
        }
    if name == "velocity_clock" and valid_duration and finite("speed_fraction") and 0 <= data["speed_fraction"] < 1 and finite("lag_s"):
        return {
            "title": "Clock lag versus speed",
            "caption": f"Special-relativity prediction for constant speed over {duration:g} s in the reference frame. The clock at {data['speed_fraction']:g}c lags by {data['lag_s']:.4g} s.",
        }
    if name == "causality_check" and finite("margin_s") and abs(data["margin_s"]) <= 1e6 and finite("interval_s2"):
        return {
            "title": "Spacetime interval versus arrival margin",
            "caption": f"Flat-spacetime calculation for events one light-second apart. The check at an arrival margin of {data['margin_s']:+g} s yields an interval of {data['interval_s2']:+.4g} s². Zero marks a lightlike separation.",
        }
    if name == "round_trip_clock" and all(finite(key) for key in ("earth_years", "traveler_years", "difference_years")):
        earth, traveler = data["earth_years"], data["traveler_years"]
        if 0 < traveler <= earth:
            return {
                "title": "Elapsed time on both clocks",
                "caption": (
                    f"At reunion after an instantaneous turnaround, Earth's clock shows {earth:.6g} years "
                    f"and the traveler's shows {traveler:.6g} years. The difference is {data['difference_years']:.6g} years."
                ),
            }
    if name == "orbit_clock" and all(finite(key) for key in (
            "altitude_km", "duration_days", *(key for _, key, _ in _ORBIT_COMPONENTS))):
        return {
            "title": "Orbit clock offset by effect",
            "caption": (
                f"At {data['altitude_km']:g} km over {data['duration_days']:g} days, the orbiting clock's "
                f"net offset from the static surface clock is {data['net_us']:+.3f} µs."
            ),
        }
    if name == "target_clock_offset" and valid_duration and all(finite(key) for key in (
            "speed_fraction", "max_speed_fraction", "lag_s", "target_lag_s")):
        speed = data["speed_fraction"]
        speed_limit = data["max_speed_fraction"]
        if (0 < speed_limit < 1 and 0 <= speed <= speed_limit
                and 0 <= data["lag_s"] <= duration and 0 <= data["target_lag_s"] <= duration):
            return {
                "title": "Speed for the requested clock lag",
                "caption": (f"Over {duration:.8g} s in the reference frame, a speed of {speed:.8g}c gives "
                            f"a lag of {data['lag_s']:.8g} s. The requested lag is {data['target_lag_s']:.8g} s."),
            }
    if name == "eccentric_orbit_clock" and all(finite(key) for key in ("period_s", "net_us", "circular_net_us")):
        samples = data.get("offset_samples_us")
        if (0 < data["period_s"] <= 500_000 and abs(data["circular_net_us"]) <= 1000
                and isinstance(samples, list) and len(samples) == 65
                and all(type(value) in (float, int) and -1000 <= value <= 1000 for value in samples)
                and samples[0] == 0 and samples[-1] == data["net_us"]):
            return {
                "title": "Clock offset over one Earth orbit",
                "caption": (f"The orbiting clock ends {data['net_us']:+.6g} µs from a static surface clock. "
                            f"A circular orbit at the same semimajor axis gives {data['circular_net_us']:+.6g} µs."),
            }
    return None


def render_plot(name, data, cache_dir):
    if not plot_spec(name, data):
        raise ValueError("This check has no figure to draw.")
    from experiments import console_python

    payload = json.dumps({"name": name, "data": data}, allow_nan=False).encode()
    if len(payload) > _MAX_RENDER_INPUT_BYTES:
        raise ValueError("The saved figure input is too large.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    config = cache_dir / "matplotlib"
    config.mkdir(exist_ok=True)
    environment = {key: os.environ[key] for key in ("APPDATA", "USERPROFILE", "SystemRoot", "WINDIR") if key in os.environ}
    environment.update(MPLCONFIGDIR=str(config), MPLBACKEND="Agg", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        with tempfile.TemporaryDirectory(prefix="render-", dir=cache_dir) as directory:
            environment.update(TMP=directory, TEMP=directory)
            result = subprocess.run(
                [console_python(), "-I", "-S", "-B", str(Path(__file__).resolve())],
                input=payload,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=environment, cwd=directory,
                timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("The figure reached its 15-second render limit. You can try again once the laptop is idle.") from error
    except OSError as error:
        raise RuntimeError("The local figure renderer could not start.") from error
    if result.returncode == 2:
        raise RuntimeError("Matplotlib is unavailable in the local Python installation.")
    if result.returncode or not result.stdout.startswith(PNG_HEADER) or len(result.stdout) > 512_000:
        raise RuntimeError("Matplotlib could not draw this figure.")
    return result.stdout


def series(name, data):
    if name == "gravity_clock":
        marked = data["height_m"], data["delta_ps"]
        span = min(10_000, max(20, abs(marked[0]) * 1.3))
        scale = data["duration_s"] * 9.81e12 / C**2
        return -span, span, lambda height: height * scale, marked, "Height difference (m)", "Clock offset (ps)"
    if name in ("velocity_clock", "target_clock_offset"):
        target_speed = name == "target_clock_offset"
        speed, lag_s = data["speed_fraction"], data["lag_s"]
        if target_speed and 1e-12 <= lag_s < 0.001:
            unit, scale = "µs", 1e-6
        elif (lag_s if target_speed else data["duration_s"]) >= 3600:
            unit, scale = "h", 3600
        else:
            unit, scale = "s", 1
        duration = data["duration_s"] / scale

        def lag(beta):
            return duration * beta * beta / (1 + math.sqrt((1 - beta) * (1 + beta)))

        if target_speed:
            stop = min(data["max_speed_fraction"], max(1e-12, 1.25 * speed) if speed else 0.95)
        else:
            stop = max(0.95, speed)
        return 0, stop, lag, (speed, lag_s / scale), "Speed / speed of light", f"Clock lag ({unit})"
    marked = data["margin_s"], data["interval_s2"]
    span = max(1, abs(marked[0]) * 0.1)
    return min(-2.5, marked[0] - span), max(0.75, marked[0] + span), lambda margin: margin * (2 + margin), marked, "Arrival margin (s)", "Spacetime interval (s²)"


def draw(name, data):
    # Matplotlib and its dependencies may live in different local installation directories.
    for directory in [*site.getsitepackages(), site.getusersitepackages()]:
        if directory not in sys.path and Path(directory).is_dir():
            sys.path.append(directory)
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        return 2

    spec = plot_spec(name, data)
    if not spec:
        return 1
    figure = Figure(figsize=(7.4, 3.7), dpi=132, layout="constrained", facecolor=PAPER)
    axes = figure.subplots()
    axes.set_facecolor(PAPER)
    axes.set_axisbelow(True)
    if name == "orbit_clock":
        labels, keys, colors = zip(*_ORBIT_COMPONENTS)
        offsets = [data[key] for key in keys]
        axes.grid(axis="x", color="#dce2df", lw=0.8)
        axes.axvline(0, color="#a6b0ae", linewidth=0.9)
        bars = axes.barh(labels, offsets, color=colors, height=0.52)
        axes.bar_label(bars, labels=[f"{offset:+.4g}" if offset else "0" for offset in offsets],
                       color=INK, padding=4)
        axes.margins(x=0.17)
        axes.invert_yaxis()
        xlabel, ylabel = "Orbiting clock minus surface clock (µs)", ""
    else:
        axes.grid(axis="y", color="#dce2df", lw=0.8)
        axes.axhline(0, color="#a6b0ae", linewidth=0.9)
        if name == "round_trip_clock":
            earth, traveler = data["earth_years"], data["traveler_years"]
            for elapsed, color, label in ((earth, INDIGO, "Earth clock"), (traveler, TEAL, "Traveler clock")):
                axes.plot((0, earth), (0, elapsed), color=color, linewidth=2, label=label)
                axes.scatter(earth, elapsed, color=color, edgecolor=PAPER, linewidth=1.2, s=53, zorder=5)
            axes.axvline(earth / 2, color="#a6b0ae", lw=0.9, ls=":", label="Turnaround")
            xlabel, ylabel = "Earth-frame time (years)", "Elapsed time on clock (years)"
        elif name == "eccentric_orbit_clock":
            offsets = data["offset_samples_us"]
            period_h = data["period_s"] / 3600
            hours = [period_h * index / (len(offsets) - 1) for index in range(len(offsets))]
            axes.plot(hours, offsets, color=INDIGO, linewidth=2, label="Integrated orbit")
            axes.plot((0, period_h), (0, data["circular_net_us"]), color=TEAL, linestyle="--", linewidth=1.6,
                      label="Circular prediction")
            xlabel, ylabel = "Time since closest approach (h)", "Satellite minus surface clock (µs)"
        else:
            start, stop, calculate, point, xlabel, ylabel = series(name, data)
            x_values = [start + index * (stop - start) / 80 for index in range(81)]
            axes.plot(x_values, [calculate(x) for x in x_values], color=INDIGO, linewidth=2, label="Model prediction")
            axes.scatter(*point, color=INDIGO, edgecolor=PAPER, linewidth=1.2, s=53, zorder=5, label="Saved check")
            if name == "causality_check":
                for boundary in (-2, 0):
                    axes.axvline(boundary, color="#a6b0ae", lw=0.8, ls=":")
        axes.yaxis.set_major_locator(MaxNLocator(5))
        axes.legend(loc="best", frameon=False, fontsize=8, labelcolor=INK)
    axes.set_title(spec["title"], loc="left", fontsize=14, weight="medium", color=INK, pad=13)
    axes.set_xlabel(xlabel, color=INK, labelpad=6)
    axes.set_ylabel(ylabel, color=INK, labelpad=6)
    axes.xaxis.set_major_locator(MaxNLocator(6))
    axes.tick_params(colors="#52615e", labelsize=9, length=0, pad=6)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["bottom", "left"]].set_color("#a6b0ae")
    FigureCanvasAgg(figure).print_png(sys.stdout.buffer)
    return 0


if __name__ == "__main__":
    def forbid_network(event, _args):
        if event.startswith("socket."):
            raise PermissionError("Network access is disabled in the figure renderer.")

    sys.addaudithook(forbid_network)
    raw = sys.stdin.buffer.read(_MAX_RENDER_INPUT_BYTES + 1)
    if len(raw) > _MAX_RENDER_INPUT_BYTES:
        raise SystemExit(1)
    payload = json.loads(raw)
    raise SystemExit(draw(payload["name"], payload["data"]))

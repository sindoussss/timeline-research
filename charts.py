"""Draw the lab's progress and the quiz comparison as PNG charts in charts/.  Run: python -B charts.py"""

import json
import sqlite3
import urllib.request
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "charts"
DATABASE = ROOT.parent.parent / "work" / "lab-runtime" / "lab.sqlite3"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
BLUE, ORANGE = "#2a78d6", "#eb6834"
LABEL_FIX = "2026-11-26T13:26:00+00:00"  # When Qwen's map instructions gained label definitions.

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.family": "Segoe UI", "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

when = lambda text: datetime.fromisoformat(text).astimezone()


def cumulative(axis, stamps, title):
    times = [when(s) for s in stamps]
    totals = list(range(1, len(times) + 1))
    axis.step(times, totals, where="post", color=BLUE, linewidth=2)
    axis.set_title(f"{title}: {len(times):,}")
    locator = mdates.AutoDateLocator(minticks=3, maxticks=4)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M", tz=times[0].tzinfo))
    axis.set_ylim(bottom=0)


def progress():
    db = sqlite3.connect(f"file:{DATABASE.as_posix()}?mode=ro", uri=True)
    column = lambda sql: [row[0] for row in db.execute(sql)]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8.4), layout="constrained")
    stamp = datetime.now().strftime("%d %b %Y %H:%M")
    figure.suptitle(f"TimeLine: what it has done and how well Qwen is learning  ·  {stamp}",
                    x=0.01, ha="left", fontsize=16, fontweight="bold")

    cumulative(axes[0, 0], column("SELECT at FROM tests ORDER BY at"), "Calculations checked")
    cumulative(axes[0, 1], column("SELECT at FROM proposals ORDER BY at"), "Papers sorted into the map")

    # Teacher agreement on the map is the one direct measure of whether Qwen is getting better.
    rows = db.execute("SELECT p.at, t.verdict FROM teacher_checks t JOIN proposals p ON p.paper_id=t.ref "
                      "WHERE t.kind='ledger' ORDER BY p.at").fetchall()
    axis = axes[1, 0]
    groups = [("Before clearer\ninstructions", [v for at, v in rows if at < LABEL_FIX]),
              ("After clearer\ninstructions", [v for at, v in rows if at >= LABEL_FIX])]
    for position, (_, verdicts) in enumerate(groups):
        agree = verdicts.count("agree")
        share = 100 * agree / len(verdicts) if verdicts else 0
        axis.bar(position, share, width=0.5, color=BLUE)
        axis.text(position, share + 3, f"{share:.0f}%  ({agree} of {len(verdicts)})", ha="center", color=INK)
    axis.set_xticks(range(len(groups)), [name for name, _ in groups])
    axis.set_ylim(0, 100)
    axis.set_xlim(-0.6, 1.6)
    axis.grid(axis="x", visible=False)
    axis.set_title("Teacher agrees with Qwen's map sorting (%)")

    axis = axes[1, 1]
    try:
        with urllib.request.urlopen("http://127.0.0.1:8765/api/state", timeout=10) as response:
            ideas = sorted(json.load(response)["ladder"]["ideas"], key=lambda i: str(i["at"]))
    except OSError:
        ideas = []
    names = [f"{i['label'].replace('journal entry', 'journal').title()} ({i['track']})" for i in ideas]
    axis.barh(range(len(ideas)), [i["level"] for i in ideas], height=0.5, color=BLUE)
    for row, idea in enumerate(ideas):
        axis.text(idea["level"] + 0.15, row, f"step {idea['level']}", va="center", color=INK)
    axis.set_yticks(range(len(ideas)), names)
    axis.invert_yaxis()
    axis.set_xlim(0, 8)
    axis.xaxis.set_major_locator(MaxNLocator(8, integer=True))
    axis.axvline(5, color=MUTED, linestyle="--", linewidth=1)
    axis.set_xlabel("Dashed line: step 5 = worth showing a physicist. Step 8 would be a discovery.", fontsize=10)
    axis.grid(axis="y", visible=False)
    axis.set_title("How far each idea got (8 steps)")
    if not ideas:
        axis.text(4, 0, "No ideas available", ha="center", color=MUTED)

    figure.savefig(OUT / "lab-progress.png", dpi=150)
    plt.close(figure)


def comparison():
    results = json.loads((OUT / "benchmark-results.json").read_text(encoding="utf-8"))
    models = sorted(results, key=lambda m: sum(r["correct"] for r in results[m]["rows"]), reverse=True)
    figure, axis = plt.subplots(figsize=(12, 1.4 * len(models) + 2.2), layout="constrained")
    for offset, (track, label, color) in enumerate((("future", "Future-travel questions", BLUE),
                                                    ("past", "Past-travel questions", ORANGE))):
        for row, model in enumerate(models):
            subset = [r for r in results[model]["rows"] if r["track"] == track]
            right = sum(r["correct"] for r in subset)
            share = 100 * right / len(subset)
            y = row + (offset - 0.5) * 0.34
            axis.barh(y, share, height=0.30, color=color, label=label if row == 0 else None)
            axis.text(share + 1, y, f"{right} of {len(subset)}", va="center", color=INK)
    pasted = {m for m in models if (OUT / f"answers-{m}.txt").is_file()}  # Run by hand, so conditions are unchecked.
    axis.set_yticks(range(len(models)), [f"{m} (pasted by you)*" if m in pasted else m for m in models])
    if pasted:
        figure.supxlabel("* Pasted answers: the lab cannot check whether search or code was used.", fontsize=10, color=MUTED)
    axis.invert_yaxis()
    axis.set_xlim(0, 112)
    axis.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    axis.grid(axis="y", visible=False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=2, frameon=False)
    count = len(next(iter(results.values()))["rows"])
    axis.set_title(f"Closed-book time-travel physics quiz: {count} questions, no tools, no web search", pad=14)
    figure.savefig(OUT / "ai-comparison.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    progress()
    comparison()
    print("saved", OUT / "lab-progress.png", "and", OUT / "ai-comparison.png")

from __future__ import annotations

# Figures for the paper, from the results folder of mloc_benchmark.py. Run its `summary` and `explain` first.
#
#   python src/paper_figures.py --results runs/mloc36
#
#   1_malls      every mall: new walks, Android's limit on Wi-Fi scanning, and a later visit
#   2_beacons    error with everything and with beacons only, against the beacons that a phone hears
#   3_errors     how often the error stays under a given distance, one line for each mall
#   4_changes    what each change to the survey, the signals and the method costs
#   5_age        error on a later visit against the age of the survey
#
# Each is saved as .pdf for the paper and .png for a quick look. The malls used for development are left out of 1 to 4.
import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from csi_common import ensure_dir

INK, QUIET, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, MUTED = "#257de0", "#9a9a93"
SERIES = [("New walk", "Usual test", "#257de0", "o"), ("Wi-Fi every 30 s", "One Wi-Fi scan every 30 s", "#f47230", "s"), ("Later visit", "Visit at least a week later", "#00b894", "D")]


def read_malls(path: Path) -> List[Dict[str, float]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "New walk" not in rows[0]:
        raise SystemExit(f"{path} is not a table of malls made by mloc_benchmark.py summary")
    return [{k: v if k == "mall" else float(v) if v else np.nan for k, v in r.items()} for r in rows]


def prepare(ax, x: str, y: str = "") -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(QUIET)
    ax.tick_params(colors=QUIET, length=0)
    ax.set_xlabel(x, color=INK)
    ax.set_ylabel(y, color=INK)
    ax.set_axisbelow(True)


# One row for each mall, best at the top.
def draw_malls(rows, plt):
    rows = sorted(rows, key=lambda r: r["New walk"])
    fig, ax = plt.subplots(figsize=(6.5, 1.4 + 0.19 * len(rows)))
    for y, r in enumerate(rows):
        values = [r[k] for k, *_ in SERIES if np.isfinite(r[k])]
        ax.plot([min(values), max(values)], [y, y], color=GRID, lw=2, zorder=1, solid_capstyle="round")
    for key, name, colour, mark in reversed(SERIES):                     # the usual test on top
        ax.scatter([r[key] for r in rows], range(len(rows)), s=42, color=colour, marker=mark, edgecolors="white", linewidths=1, zorder=3, label=name)
    middle = float(np.median([r["New walk"] for r in rows]))
    ax.axvline(middle, color=QUIET, lw=1.5, dashes=(6, 4), zorder=2)
    ax.text(middle, len(rows) + 0.3, f"  Typical mall, usual test: {middle:.1f} m", color=QUIET, va="center", ha="left", fontsize=8)
    ax.set_ylim(len(rows) + 1.2, -0.8)
    ax.set_yticks([])
    ax.set_xlim(left=0)
    ax.xaxis.grid(color=GRID, lw=1)
    prepare(ax, "Median error, m", f"{len(rows)} malls, from the lowest error to the highest")
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)
    return fig


def draw_beacons(rows, plt):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.array([max(r["beacons_heard_per_scan"], 0.05) for r in rows])
    ax.vlines(x, [r["New walk"] for r in rows], [r["Beacons only"] for r in rows], color=GRID, lw=2, zorder=1)
    for key, name, colour, mark in (("Beacons only", "Beacons only, as on an iPhone", BLUE, "s"), ("New walk", "Wi-Fi and beacons", MUTED, "o")):
        ax.scatter(x, [r[key] for r in rows], s=42, color=colour, marker=mark, edgecolors="white", linewidths=1, zorder=3, label=name)
    scale_log(ax.xaxis, ax.set_xscale, x, (0.1, 0.3, 1, 3, 10, 30, 100))
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
    ax.yaxis.grid(color=GRID, lw=1)
    prepare(ax, "Beacons heard per scan (log scale)", "Median error, m")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, handletextpad=0.2, borderaxespad=0.2)
    return fig


def scale_log(axis, set_scale, values, ticks) -> None:
    set_scale("log")
    low, high = np.nanmin(values) / 1.6, np.nanmax(values) * 1.6
    ticks = [t for t in ticks if low <= t <= high]
    axis.set_ticks(ticks, [f"{t:g}" for t in ticks])
    axis.set_ticks([], minor=True)


# Group, label, name in summary_*_changes.csv, and -1 where the table gives the gain from having it.
CHANGES = [("Survey", "A quarter of the survey walks", "survey 25 %", 1), ("Survey", "Half of the survey walks", "survey 50 %", 1),
           ("Survey", "No survey walk from the same half hour*", "no walk from the same half hour, covered points", 1),
           ("Signals", "Beacons only, no Wi-Fi", "new-walk, beacons only - all Wi-Fi", 1), ("Signals", "No beacons, if Wi-Fi is every 30 s", "beacons 0 %, Wi-Fi every 30 s", 1),
           ("Signals", "Wi-Fi every 30 s", "new-walk, Wi-Fi every 30 s - all Wi-Fi", 1), ("Signals", "No beacons", "beacons 0 %, all Wi-Fi", 1),
           ("Method", "k-NN instead of the hybrid", "Hybrid - k-NN", -1), ("Method", "No steps and no floor plan", "Steps and floor plan", -1),
           ("Method", "No magnetic field", "Magnetic field: new-walk", -1), ("Method", "No floor plan", "without plan", 1)]


def draw_changes(table: Dict[str, Tuple[float, float, float]], plt):
    rows = [(g, label, *sorted(sign * v for v in table[name])) for g, label, name, sign in CHANGES if name in table and np.isfinite(table[name]).all()]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 0.9 + 0.27 * len(rows)))
    y, last, places = 0.0, None, []
    for group, label, low, mid, high in rows:
        y += 1.6 if last not in (None, group) else 1.0
        colour = BLUE if group == "Survey" else MUTED
        ax.plot([low, high], [y, y], color=colour, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([mid], [y], s=42, color=colour, edgecolors="white", linewidths=1, zorder=3)
        ax.annotate("0.0" if abs(mid) < 0.05 else f"{mid:+.1f}".replace("-", "\u2212"), (high, y), xytext=(6, 0), textcoords="offset points", va="center", color=INK)
        ax.annotate(label, (0, y), xytext=(-205, 0), textcoords="offset points", xycoords=("axes fraction", "data"), va="center", color=INK)
        if group != last:
            ax.annotate(group, (0, y), xytext=(-255, 0), textcoords="offset points", xycoords=("axes fraction", "data"), va="center", color=INK, fontweight="bold")
        last = group
        places.append(y)
    ax.axvline(0, color=QUIET, lw=1, zorder=1)
    ax.set_ylim(places[-1] + 0.8, places[0] - 0.8)
    ax.set_yticks([])
    ax.xaxis.grid(color=GRID, lw=1)
    prepare(ax, "Metres added to the mean error, with 95 % intervals over malls")
    return fig


def draw_age(rows: List[Dict[str, str]], plt):
    find = lambda split: {r["mall"]: r for r in rows if r["split"] == split}
    before, later = find("first visit again"), find("later-visit")
    malls = [m for m in later if m in before]
    if len(malls) < 3:
        return None
    days, a, b = (np.array([float(t[m][k]) for m in malls]) for t, k in ((later, "days_after_last_training_walk"), (before, "median_error"), (later, "median_error")))
    days = np.maximum(days, 1)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.vlines(days, a, b, color=GRID, lw=2, zorder=1)
    ax.scatter(days, a, s=42, color=MUTED, edgecolors="white", linewidths=1, zorder=2, label="First visit (control)")
    ax.scatter(days, b, s=42, color=BLUE, marker="D", edgecolors="white", linewidths=1, zorder=3, label="Later visit")
    for m, x, y in zip(malls, days, b):
        if y > 10 and later[m]["strong_wifi_known"]:
            ax.annotate(f"{y:.0f} m, {float(later[m]['strong_wifi_known']):.0%} of strong Wi-Fi known".replace("%", " %"), (x, y), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", color=INK, fontsize=8)
    scale_log(ax.xaxis, ax.set_xscale, days, (3, 10, 30, 100, 300, 1000))
    scale_log(ax.yaxis, ax.set_yscale, np.concatenate([a, b]), (1, 2, 5, 10, 20, 40))
    ax.yaxis.grid(color=GRID, lw=1)
    prepare(ax, "Days between the survey and the later visit (log scale)", "Median error, m (log scale)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, handletextpad=0.2, borderaxespad=0.2)
    return fig


def draw_errors(rows, plt):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    share = np.arange(5, 100, 5)
    curves = np.array([[r[f"error_{q}"] for q in share] for r in rows])
    for c in curves:
        ax.plot(c, share, color="#c4c4c4", lw=1, zorder=1)
    typical = np.median(curves, axis=0)
    ax.plot(typical, share, color=SERIES[0][2], lw=2, zorder=3)
    for q in (50, 90):
        value = typical[list(share).index(q)]
        ax.scatter([value], [q], s=42, color=SERIES[0][2], edgecolors="white", linewidths=1, zorder=4)
        ax.annotate(f"{q} % within {value:.1f} m", (value, q), xytext=(8, -3), textcoords="offset points", color=INK, fontsize=9, va="top",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85}, zorder=5)
    ax.set_xlim(0, min(40, 5 * np.ceil(curves.max() / 5)))
    ax.set_ylim(0, 100)
    ax.yaxis.grid(color=GRID, lw=1)
    prepare(ax, "Error, m", "Share of positions with a smaller error, %")
    ax.plot([], [], color=SERIES[0][2], lw=2, label="Typical mall")
    ax.plot([], [], color="#c4c4c4", lw=1, label="Each mall")
    ax.legend(loc="lower right", frameon=False)
    return fig


def draw(results: Path, out: Path) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none"})      # type 42: journals ask for embedded fonts
    stem = next((n for n in ("summary_selected", "summary") if (results / f"{n}_malls.csv").exists()), None)
    if stem is None:
        raise SystemExit(f"{results} holds no summary_malls.csv. Run mloc_benchmark.py summary first.")
    rows, made = read_malls(results / f"{stem}_malls.csv"), []
    figures = [("1_malls", lambda: draw_malls(rows, plt)), ("2_beacons", lambda: draw_beacons(rows, plt)), ("3_errors", lambda: draw_errors(rows, plt))]
    changes, explained = results / f"{stem}_changes.csv", results / "explain.csv"
    if changes.exists():
        with open(changes, newline="", encoding="utf-8") as f:
            table = {r["change"]: (float(r["low"]), float(r["metres"]), float(r["high"])) for r in csv.DictReader(f)}
        figures.append(("4_changes", lambda: draw_changes(table, plt)))
    if explained.exists():
        with open(explained, newline="", encoding="utf-8") as f:
            visits = list(csv.DictReader(f))
        figures.append(("5_age", lambda: draw_age(visits, plt)))
    ensure_dir(out)
    for name, function in figures:
        fig = function()
        if fig is None:
            continue
        for kind in ("pdf", "png"):
            made.append(out / f"{name}.{kind}")
            fig.savefig(made[-1], bbox_inches="tight", dpi=200)
        plt.close(fig)
    return made


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Draw the figures of the paper")
    p.add_argument("--results", type=Path, required=True, help="Results folder of mloc_benchmark.py")
    p.add_argument("--out-dir", type=Path, help="Default: the folder figures inside the results")
    args = p.parse_args(argv)
    print("\n".join(str(f) for f in draw(args.results, args.out_dir or args.results / "figures")))


if __name__ == "__main__":
    main()

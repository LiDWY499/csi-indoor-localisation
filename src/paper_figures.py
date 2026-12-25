from __future__ import annotations

# Figures for the paper, from the table with one line per mall that `mloc_benchmark.py summary` writes.
#
#   python src/paper_figures.py --malls runs/mloc36/summary_selected_malls.csv --out-dir runs/mloc36/figures
#
#   1_malls      every mall: new walks, Android's limit on Wi-Fi scanning, and a later visit
#   2_beacons    error against the beacons that a phone hears
#   3_errors     how often the error stays under a given distance, one line for each mall
#
# Each is saved as .pdf for the paper and .png for a quick look.
import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from csi_common import ensure_dir

INK, QUIET, GRID = "#191919", "#666666", "#e3e3e3"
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
    ax.vlines(x, [r["New walk"] for r in rows], [r["Wi-Fi every 30 s"] for r in rows], color=GRID, lw=2, zorder=1)
    for key, name, colour, mark in SERIES[:2][::-1]:
        ax.scatter(x, [r[key] for r in rows], s=42, color=colour, marker=mark, edgecolors="white", linewidths=1, zorder=3, label=name)
    ax.set_xscale("log")
    ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100) if x.min() / 1.6 <= t <= x.max() * 1.6]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(color=GRID, lw=1)
    prepare(ax, "Beacons heard per scan (log scale)", "Median error, m")
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, handletextpad=0.2, borderaxespad=0.2)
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


def draw(malls: Path, out: Path) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none"})      # type 42: journals ask for embedded fonts
    rows, made = read_malls(malls), []
    ensure_dir(out)
    for name, function in (("1_malls", draw_malls), ("2_beacons", draw_beacons), ("3_errors", draw_errors)):
        fig = function(rows, plt)
        for kind in ("pdf", "png"):
            made.append(Path(out) / f"{name}.{kind}")
            fig.savefig(made[-1], bbox_inches="tight", dpi=200)
        plt.close(fig)
    return made


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Draw the figures of the paper")
    p.add_argument("--malls", type=Path, required=True, help="summary_selected_malls.csv, or summary_malls.csv for all malls")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args(argv)
    print("\n".join(str(f) for f in draw(args.malls, args.out_dir)))


if __name__ == "__main__":
    main()

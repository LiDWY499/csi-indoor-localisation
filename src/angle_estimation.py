from __future__ import annotations

# Transmitter-direction estimation on the Figshare dataset from antenna phase differences.
#
# A plane wave from angle t (0 = broadside of the 3-antenna array) reaches neighbouring antennas with
# a phase difference of 2 pi (spacing / wavelength) sin(t). No location model is trained. The receiver
# adds an unknown constant phase to each antenna, so the offsets are measured at one direction (the
# source) and the other direction (the target) is then estimated without using any of its labels.
#
# On the real recordings the offsets are not constant: they appear to jump by 180 degrees between
# recordings, so this method fails there. See docs/RESULTS.md.
#
# The dataset does not say which way the antennas are numbered along the array. One calibration
# direction cannot reveal it, so the calibrated result is reported for both orders. Choosing the order
# by its target error would use target labels.
import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from csi_common import ensure_dir, save_json
from figshare_intel5300_prepare import FILENAME_RE, canonical_csi, load_mat_array, parse_file_metadata

GRID_DEG = np.arange(-90.0, 90.5, 0.5)


# Expected antenna responses, one row per angle.
def steering(angle_deg: np.ndarray, order: int, spacing: float) -> np.ndarray:
    phase = 2 * np.pi * spacing * np.sin(np.radians(np.atleast_1d(angle_deg)))
    return np.exp(1j * order * phase[:, None] * np.arange(3)[None, :])


# Antenna correlation (3 x 3) of each window, averaged over its packets and subcarriers and scaled to a
# unit diagonal. Phase and timing errors shared by the antennas cancel in the products.
def window_correlations(H: np.ndarray, window_size: int) -> np.ndarray:
    n = len(H) // window_size
    if n == 0:
        raise ValueError(f"A recording has {len(H)} packets, fewer than one window of {window_size}.")
    H = np.asarray(H[: n * window_size], dtype=np.complex64).reshape(n, window_size, 3, 30)
    R = np.einsum("wpak,wpbk->wab", H, H.conj()) / (window_size * 30)
    power = np.sqrt(np.clip(np.einsum("waa->wa", R).real, 1e-12, None))
    return R / (power[:, :, None] * power[:, None, :])


# Phase each antenna adds, relative to antenna 1, given recordings from a known direction.
def antenna_offsets(R: np.ndarray, angle_deg: float, order: int, spacing: float) -> np.ndarray:
    a = steering(angle_deg, order, spacing)[0]
    return np.angle(R[:, :, 0].mean(axis=0) * np.conj(a) * a[0])


# Beam scan: the angle whose expected response matches the window best.
def estimate_angles(R: np.ndarray, offsets: np.ndarray, order: int, spacing: float) -> np.ndarray:
    A = steering(GRID_DEG, order, spacing) * np.exp(1j * offsets)[None, :]
    power = np.einsum("ga,wab,gb->wg", A.conj(), R, A, optimize=True).real
    return GRID_DEG[power.argmax(axis=1)]


def load_correlations(data_dir: Path, max_packets, window_size: int) -> List[Dict]:
    out = []
    for path in sorted(p for p in data_dir.rglob("*.mat") if FILENAME_RE.search(p.name)):
        _, angle, distance = parse_file_metadata(path)
        H = canonical_csi(load_mat_array(path, max_packets))[:max_packets]
        if not np.iscomplexobj(H):
            raise ValueError(f"{path.name} holds real values; angles need complex CSI.")
        out.append({"angle": angle, "distance": distance, "R": window_correlations(H, window_size)})
        print(f"Loaded {path.name}: {len(H)} packets, {len(out[-1]['R'])} windows")
    if not out:
        raise FileNotFoundError(f"No Figshare files like loc_30deg_1m.mat were found under {data_dir}.")
    return out


def run_direction(recs: List[Dict], source: float, spacing: float) -> Tuple[List[Dict], Dict]:
    src = [r for r in recs if r["angle"] == source]
    tgt = [r for r in recs if r["angle"] != source]
    if not src or not tgt:
        raise ValueError("Recordings from both directions are needed.")
    # The first half of each source recording calibrates; the second half is the matched check.
    half = lambda r: max(len(r["R"]) // 2, 1)
    cal = np.concatenate([r["R"][: half(r)] for r in src])
    zero = np.zeros(3)

    # Without calibration the order can be chosen on source data, because the offsets are not free.
    source_error = {o: np.abs(estimate_angles(cal, zero, o, spacing) - source).mean() for o in (1, -1)}
    best = min(source_error, key=source_error.get)
    methods = {"uncalibrated": (zero, best)}
    diagnostics = {"source_angle": source, "uncalibrated_order_from_source": best}
    for o in (1, -1):
        name = f"calibrated_order{o:+d}"
        methods[name] = (antenna_offsets(cal, source, o, spacing), o)
        diagnostics[f"{name}_offsets_deg"] = np.degrees(methods[name][0]).round(1).tolist()
        diagnostics[f"{name}_offsets_deg_per_recording"] = {
            f"{r['distance']:g}m": np.degrees(antenna_offsets(r["R"][: half(r)], source, o, spacing)).round(1).tolist()
            for r in src
        }

    rows = []
    for name, (offsets, order) in methods.items():
        for part, group in (("source_later_half", src), ("target", tgt)):
            for r in group:
                R = r["R"][half(r):] if part == "source_later_half" else r["R"]
                if len(R) == 0:
                    continue
                est = estimate_angles(R, offsets, order, spacing)
                err = np.abs(est - r["angle"])
                rows.append({
                    "source_angle": source, "method": name, "part": part, "true_angle": r["angle"],
                    "distance_m": r["distance"], "windows": len(R), "median_estimate_deg": float(np.median(est)),
                    "mean_abs_error_deg": float(err.mean()), "median_abs_error_deg": float(np.median(err)),
                })
    return rows, diagnostics


# One line per method and part; each recording counts equally.
def summarise(rows: List[Dict]) -> List[Dict]:
    out = []
    for key in dict.fromkeys((r["source_angle"], r["method"], r["part"]) for r in rows):
        sel = [r for r in rows if (r["source_angle"], r["method"], r["part"]) == key]
        errors = [r["mean_abs_error_deg"] for r in sel]
        out.append({
            "source_angle": key[0], "method": key[1], "part": key[2], "recordings": len(sel),
            "mean_abs_error_deg": float(np.mean(errors)), "worst_recording_deg": float(np.max(errors)),
        })
    return out


def write_markdown(path: Path, summary: List[Dict], rows: List[Dict], args) -> None:
    lines = [f"Window {args.window_size} packets | antenna spacing {args.spacing:g} wavelengths", ""]
    lines += ["| Calibrated at | Method | Tested on | Recordings | Mean absolute error (deg) | Worst recording (deg) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in summary:
        lines.append(f"| {r['source_angle']:g} | {r['method']} | {r['part']} | {r['recordings']} | "
                     f"{r['mean_abs_error_deg']:.1f} | {r['worst_recording_deg']:.1f} |")
    for source in dict.fromkeys(r["source_angle"] for r in rows):
        target = next(r["true_angle"] for r in rows if r["source_angle"] == source and r["part"] == "target")
        lines.append(f"| {source:g} | always answer the source angle | target | – | {abs(target - source):.1f} | {abs(target - source):.1f} |")
        lines.append(f"| {source:g} | always answer 0 (broadside) | target | – | {abs(target):.1f} | {abs(target):.1f} |")
    lines += ["", "Both antenna orders are shown because the dataset does not state it. "
              "Do not pick one by its target error.", "",
              "| Calibrated at | Method | True angle | Distance (m) | Median estimate (deg) |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {r['source_angle']:g} | {r['method']} | {r['true_angle']:g} | {r['distance_m']:g} | {r['median_estimate_deg']:.1f} |"
              for r in rows if r["part"] == "target"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args) -> List[Dict]:
    recs = load_correlations(Path(args.data_dir), args.max_packets_per_condition, args.window_size)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    rows, diagnostics = [], []
    for source in (30.0, -60.0):
        r, d = run_direction(recs, source, args.spacing)
        rows += r
        diagnostics.append(d)
    summary = summarise(rows)
    for name, table in (("results.csv", rows), ("summary.csv", summary)):
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    save_json(out_dir / "config.json", {**vars(args), "diagnostics": diagnostics})
    write_markdown(out_dir / "summary.md", summary, rows, args)
    print((out_dir / "summary.md").read_text(encoding="utf-8"))
    return rows


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Estimate the transmitter's direction from antenna phase differences (Figshare dataset)")
    p.add_argument("--data-dir", required=True, help="Folder containing the 10 loc_*.mat files")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--window-size", type=int, default=100, help="Packets per angle estimate (100 packets is 40 ms)")
    p.add_argument("--max-packets-per-condition", type=int, default=50000)
    p.add_argument("--spacing", type=float, default=0.5, help="Antenna spacing in wavelengths (the dataset states half a wavelength)")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())

from __future__ import annotations

# Two more public CSI datasets for the report's Transformer.
#
# prepare-csu   CSUIndoorLoc-CSI-RSSI (https://github.com/EPIC-CSU/csi-rssi-dataset-indoor-nav): corridors of a
#               university building. Writes a file for matched_benchmark.py, for one of two tests:
#                 moved      the dataset's own test recordings, made minutes later and about half a metre from
#                            the reference points (0.2 to 0.9 in the dataset's coordinates)
#                 same-spot  a later part of each reference recording, so nothing has moved
# spacing       OpenCSI (https://figshare.com/articles/dataset/openCSI/19596379): a robot recorded LTE signals
#               every centimetre along eight 5 m lines, 50 cm apart. Trains on points a given distance apart and
#               tests on the points furthest from them, to see how dense a survey has to be.
# coherence     OpenCSI: how alike are the fingerprints of two points, by the distance between them?
import argparse
import csv
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from csi_common import ensure_dir


# Amplitudes of the 56 subcarriers in use (20 MHz, 64 bins), from a Nexmon capture.
def read_nexmon(path: Path) -> np.ndarray:
    raw, at, rows = path.read_bytes(), 24, []
    while at + 16 <= len(raw):
        size = struct.unpack("<I", raw[at + 8:at + 12])[0]
        body = raw[at + 16 + 42:at + 16 + size]                # after the Ethernet, IP and UDP headers
        if body[:2] == b"\x11\x11":
            if len(body) not in (274, 278):      # 18-byte header and 64 subcarriers; a few frames carry 4 more bytes
                raise ValueError(f"{path.name}: CSI payload of {len(body)} bytes. Only 20 MHz captures (64 subcarriers) can be read.")
            iq = np.frombuffer(body[18:18 + 256], dtype="<i2").reshape(64, 2).astype(np.float32)
            rows.append(np.hypot(iq[:, 0], iq[:, 1]))
        at += 16 + size
    if not rows:
        raise ValueError(f"{path.name}: no CSI frames found")
    amplitude = np.fft.fftshift(np.array(rows), axes=1)
    return amplitude[:, np.r_[4:32, 33:61]]                     # without guard bins and the centre bin


# Each split is a list of (location index, packets, true position). Training always uses the reference
# recordings; see the top of this file for the two tests.
def csu_splits(recordings: Dict[str, np.ndarray], tests: Dict[str, Tuple[np.ndarray, Tuple[float, float]]], where: Dict[str, Tuple[float, float]],
               test: str, max_packets: int):
    thin = lambda X: X[np.linspace(0, len(X) - 1, min(len(X), max_packets)).astype(int)]
    train, held = [], []
    for i, name in enumerate(sorted(recordings)):
        X = recordings[name]
        if test == "same-spot":      # train on the first 80 %, leave a gap, test on 300 packets from the last tenth
            train.append((i, thin(X[: int(0.8 * len(X))]), where[name]))
            held.append((i, X[int(0.9 * len(X)):][:300], where[name]))
        else:
            train.append((i, thin(X), where[name]))
            if name in tests:
                held.append((i, *tests[name]))
    return train, held


def prepare_csu(args) -> None:
    import openpyxl
    root, coords = Path(args.data_dir), {"ref": {}, "test": {}}
    for sheet in openpyxl.load_workbook(root / "locations" / "location_coords.xlsx", data_only=True):
        kind = sheet.title.split("_")[0]
        if kind in coords:
            for row in sheet.iter_rows(min_row=2, values_only=True):
                if row[0] and row[1] is not None:
                    coords[kind][str(row[0])] = (float(row[1]), float(row[2]))
    name_of = lambda p: p.stem.split("_", 1)[1].rsplit("_", 1)[0]
    files = {split: {name_of(p): p for p in sorted((root / "data" / split).glob(f"{split}_*.pcap"))} for split in ("ref", "test")}
    names = sorted(set(files["ref"]) & set(coords["ref"]))
    recordings = {n: read_nexmon(files["ref"][n]) for n in names}
    tests = {n: (read_nexmon(files["test"][n]), coords["test"][n]) for n in names if n in files["test"] and n in coords["test"]}
    train, held = csu_splits(recordings, tests, coords["ref"], args.test, args.max_packets)
    where = np.array([coords["ref"][n] for n in names], dtype=np.float32)
    out = {}
    for split, parts in (("train", train), ("test", held)):
        out[f"X_{split}"] = np.concatenate([X for _, X, _ in parts])
        out[f"rp_{split}"] = out[f"rec_{split}"] = np.repeat([i for i, _, _ in parts], [len(X) for _, X, _ in parts])
        out[f"y_{split}"] = np.concatenate([np.repeat(np.array([xy], dtype=np.float32), len(X), axis=0) for _, X, xy in parts])
    mean, std = out["X_train"].mean(axis=0), np.maximum(out["X_train"].std(axis=0), 1e-6)
    for split in ("train", "test"):
        out[f"X_{split}"] = ((out[f"X_{split}"] - mean) / std).astype(np.float32)
    ensure_dir(Path(args.out).parent)
    np.savez(args.out, **out, rp_coords=np.column_stack([np.arange(len(names)), where]), coord_unit="grid")
    moved = [float(np.linalg.norm(np.subtract(xy, where[i]))) for i, _, xy in held]
    print(f"{len(names)} locations, {len(held)} tested ({args.test}), {len(out['X_train'])}/{len(out['X_test'])} packets; "
          f"test points are a median of {np.median(moved):.2f} from their reference point")


# ---------------------------------------------------------------- OpenCSI

# Amplitudes of 39 subcarriers from four antennas for `keep` snapshots in a row at every point.
def load_opencsi(path: Path, keep: int, cache: Path):
    if cache.exists():
        with np.load(cache) as z:
            return z["X"], z["xy"]
    import h5py
    with h5py.File(path) as f:
        xy_all = f["y"]["table"]["values_block_0"].astype(float) / 100
        place = np.r_[0, np.cumsum(np.any(np.diff(xy_all, axis=0) != 0, axis=1))]
        first = np.flatnonzero(np.r_[True, np.diff(place) > 0])
        count = np.diff(np.r_[first, len(place)])
        table = f["X"]["table"]
        X, xy = [], []
        taps = len(table) // len(xy_all)
        for a, n in zip(first, count):
            if n < keep:
                continue
            rows = table[a * taps:(a + keep) * taps]["values_block_1"][:, ::2]      # amplitude, phase, amplitude, ...
            X.append(rows.reshape(keep, taps * 4))
            xy.append(xy_all[a])
    X, xy = np.array(X, dtype=np.float32), np.array(xy)
    np.savez(cache, X=X, xy=xy)
    return X, xy


# Training points every `spacing` metres along each line. Test and validation points sit midway between them,
# in alternate gaps, so both are equally far from the training points and never next to each other.
def spacing_split(xy: np.ndarray, spacing: float):
    step = int(round(spacing * 100))
    if step < 2:
        raise ValueError("The points are 1 cm apart, so the spacing must be at least 0.02 m")
    along, line = np.round(xy[:, 0] * 100).astype(int), np.round(xy[:, 1] * 100).astype(int)
    if np.ptp(along) < np.ptp(line) and len(np.unique(along)) < len(np.unique(line)):
        along, line = line, along
    phase, gap = along % step, along // step
    midway = phase == step // 2
    return np.flatnonzero(phase == 0), np.flatnonzero(midway & (gap % 2 == 1)), np.flatnonzero(midway & (gap % 2 == 0)), line


# Mean correlation between the fingerprints of two points on one survey line, by the distance between them.
# Returns (distance, correlation, number of pairs) for each distance.
def coherence(F: np.ndarray, along_cm: np.ndarray, line: np.ndarray, distances) -> List[Tuple[int, float, int]]:
    F = (F - F.mean(axis=0)) / np.maximum(F.std(axis=0), 1e-9)
    G = F - F.mean(axis=1, keepdims=True)
    G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    at = {(l, a): i for i, (l, a) in enumerate(zip(line.tolist(), along_cm.tolist()))}
    out = []
    for d in distances:
        pairs = np.array([(i, at[l, a + d]) for (l, a), i in at.items() if (l, a + d) in at])
        out.append((int(d), float((G[pairs[:, 0]] * G[pairs[:, 1]]).sum(axis=1).mean()) if len(pairs) else float("nan"), len(pairs)))
    return out


def coherence_experiment(args) -> None:
    from scipy.special import j0
    out = Path(args.out_dir)
    ensure_dir(out)
    X, xy = load_opencsi(Path(args.data), 40, out / "opencsi_small.npz")
    along, line = np.round(xy[:, 0] * 100).astype(int), np.round(xy[:, 1] * 100).astype(int)
    wavelength = 29979.2458 / args.frequency_mhz      # cm
    rows = coherence(X.mean(axis=1), along, line, list(range(1, 31)) + [40, 50, 75, 100])
    print(f"wavelength {wavelength:.1f} cm")
    with open(out / "coherence.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["distance_cm", "wavelengths", "correlation", "pairs", "isotropic_scattering_model"])
        for d, c, n in rows:
            model = float(j0(2 * np.pi * d / wavelength) ** 2)      # Clarke's model for the signal envelope
            w.writerow([d, round(d / wavelength, 3), round(c, 4), n, round(model, 4)])
            print(f"{d:4d} cm  {d / wavelength:5.2f} wavelengths  correlation {c:5.2f}  (model {model:4.2f}, {n} pairs)")


def spacing_experiment(args) -> None:
    from held_out_points import best_constant, errors, fit_knn, fit_neural
    from matched_benchmark import PointBootstrap
    out = Path(args.out_dir)
    ensure_dir(out)
    X, xy = load_opencsi(Path(args.data), 40, out / "opencsi_small.npz")
    print(f"{len(X)} points, {X.shape[2]} features, x {xy[:, 0].min():.2f}-{xy[:, 0].max():.2f} m, y {xy[:, 1].min():.2f}-{xy[:, 1].max():.2f} m")
    rows = []

    def compare(label, tr, va, te):
        mean, std = X[tr].mean(axis=(0, 1)), np.maximum(X[tr].std(axis=(0, 1)), 1e-6)

        def windows(points):
            w = ((X[points] - mean) / std).reshape(-1, 10, X.shape[2]).astype(np.float32)
            return w, np.repeat(xy[points], 4, axis=0), np.repeat(points, 4)

        (Xtr, ytr, rtr), (Xva, yva, _), (Xte, yte, rte) = windows(tr), windows(va), windows(te)
        gap = np.linalg.norm(xy[te][:, None] - xy[tr][None], axis=2).min(axis=1).mean()
        boot = PointBootstrap(np.unique(rte, return_inverse=True)[1], 2000)
        predictions = {"constant": np.repeat(best_constant(xy[tr])[None], len(yte), axis=0)}
        for name in args.methods:
            t0 = time.time()
            fitted = fit_knn(Xtr, ytr, rtr, Xva, yva, args.seed, args) if name == "knn" else fit_neural(name, Xtr, ytr, rtr, Xva, yva, args.seed, args)
            predictions[name] = fitted[0](Xte)
            print(f"  {label} {name} {time.time() - t0:.0f}s", flush=True)
        for name, p in predictions.items():
            e = errors(p, yte)
            m, low, high = boot.interval(e)
            rows.append({"test": label, "training_points": len(tr), "test_points": len(te), "nearest_training_point_m": round(float(gap), 3), "method": name,
                         "median_m": float(np.median(e)), "mean_m": m, "mean_low": low, "mean_high": high})
            print(f"{label:<16} {name:<20} median {np.median(e):.2f} m  mean {m:.2f} [{low:.2f}, {high:.2f}]", flush=True)

    rng = np.random.default_rng(args.seed)
    line = None
    for s in args.spacing:
        tr, va, te, line = spacing_split(xy, s)
        if len(va) > 300:
            va = np.sort(rng.choice(va, 300, replace=False))
        te = np.setdiff1d(te, va)
        compare(f"every {s * 100:g} cm", tr, va, te)
    if args.lines:
        lines = np.unique(line)
        middle, beside = lines[len(lines) // 2], lines[len(lines) // 2 - 2]
        use = np.arange(len(xy))[:: 5]
        compare("missing line", use[~np.isin(line[use], [middle, beside])], use[line[use] == beside], use[line[use] == middle])
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Test the models on two more public CSI datasets")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("prepare-csu")
    c.add_argument("--data-dir", required=True, help="Clone of csi-rssi-dataset-indoor-nav")
    c.add_argument("--out", required=True, help="Output .npz file")
    c.add_argument("--max-packets", type=int, default=1000, help="Training packets per location, spread evenly over the recording")
    c.add_argument("--test", choices=["moved", "same-spot"], default="moved")
    c.set_defaults(func=prepare_csu)
    c = sub.add_parser("spacing")
    c.add_argument("--data", required=True, help="data.h5 from openCSI.zip")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--spacing", nargs="+", type=float, default=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0], help="Metres between training points along each line")
    c.add_argument("--methods", nargs="+", default=["knn", "transformer_coord"])
    c.add_argument("--lines", action="store_true", help="Also leave out a whole line")
    c.add_argument("--epochs", type=int, default=None)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--cpu", action="store_true")
    c.set_defaults(func=spacing_experiment)
    c = sub.add_parser("coherence")
    c.add_argument("--data", required=True, help="data.h5 from openCSI.zip")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--frequency-mhz", type=float, default=2130.3, help="Carrier frequency; OpenCSI used LTE channel (EARFCN) 203")
    c.set_defaults(func=coherence_experiment)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

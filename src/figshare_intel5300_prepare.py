


from __future__ import annotations

# Prepares the Figshare Intel 5300 device-to-device dataset. The transmitter stood at two directions
# (bearings) from the receiver, 30 and -60 degrees from the antenna array's broadside, at 1-5 m.
import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from csi_common import UNIT_METRES, apply_minmax, ensure_dir, fit_minmax, save_json

try:
    import scipy.io as sio
except Exception as e:
    sio = None

try:
    import h5py
except Exception:
    h5py = None


FEATURE_KINDS = ["amplitude", "antenna-phase", "subcarrier-phase"]
FILENAME_RE = re.compile(r"loc_(30deg|minus60deg)_(\d+)m\.mat$", re.IGNORECASE)


@dataclass
class Condition:
    file: str
    angle_label: str
    angle_deg: float
    distance_m: float
    X: np.ndarray


def parse_file_metadata(path: Path) -> Tuple[str, float, float]:
    m = FILENAME_RE.search(path.name)
    if not m:
        raise ValueError(f"Could not parse angle/distance from filename: {path.name}")
    angle_label = m.group(1).lower()
    distance = float(m.group(2))
    angle = 30.0 if angle_label == "30deg" else -60.0
    return angle_label, angle, distance


# MATLAB v7.3 files are HDF5. Axes come out reversed (packets first) and complex numbers
# are stored as (real, imag) records, which NumPy cannot treat as complex directly.
def load_hdf5_array(path: Path, max_packets: Optional[int]) -> np.ndarray:
    if h5py is None:
        raise RuntimeError("This MAT file is v7.3/HDF5. Install h5py: pip install h5py")
    with h5py.File(path, "r") as f:
        if "csi_complex_data" not in f:
            raise ValueError(f"Could not find 'csi_complex_data' in HDF5 MAT file {path}; keys={list(f.keys())}")
        dset = f["csi_complex_data"]
        # Read only the packets that will be used; the files are 170-300 MB each.
        arr = dset[:max_packets] if dset.shape[1:] in {(30, 3), (3, 30)} else dset[()]
    if arr.dtype.names:
        real, imag = arr.dtype.names
        arr = arr[real] + 1j * arr[imag]
    return arr


def load_mat_array(path: Path, max_packets: Optional[int] = None) -> np.ndarray:
    if sio is None:
        raise RuntimeError("scipy is required to read MATLAB .mat files. Install with: pip install scipy")
    try:
        mat = sio.loadmat(path)
    except NotImplementedError:
        return load_hdf5_array(path, max_packets)
    if "csi_complex_data" in mat:
        return np.asarray(mat["csi_complex_data"])
    keys = [k for k in mat.keys() if not k.startswith("__")]
    three_d_keys = [k for k in keys if np.asarray(mat[k]).ndim == 3]
    if len(three_d_keys) == 1:
        print(f"[WARN] {path.name}: using key {three_d_keys[0]!r}; expected 'csi_complex_data'.")
        return np.asarray(mat[three_d_keys[0]])
    raise ValueError(f"Could not find 'csi_complex_data' in {path}; keys={keys}")


# Reorder to packets x 3 antennas x 30 subcarriers.
def canonical_csi(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CSI matrix, got shape {arr.shape}")

    if arr.shape[:2] == (3, 30):
        return np.transpose(arr, (2, 0, 1))
    if arr.shape[:2] == (30, 3):
        return np.transpose(arr, (2, 1, 0))
    if arr.shape[1:] == (3, 30):
        return arr
    if arr.shape[1:] == (30, 3):
        return np.transpose(arr, (0, 2, 1))
    raise ValueError(f"Unsupported CSI shape {arr.shape}; expected 3x30xN or equivalent.")


# Phase is only used as differences, given as cosine and sine so that -180 and 180 degrees match.
def _cos_sin(product: np.ndarray) -> np.ndarray:
    phase = np.angle(product).reshape(len(product), -1)
    return np.concatenate([np.cos(phase), np.sin(phase)], axis=1).astype(np.float32)


#   amplitude         90 values
#   antenna-phase     120 values: neighbouring antennas, same subcarrier. The random phase and timing
#                     error of each packet are shared by the antennas, so they cancel. Depends on the
#                     transmitter's direction.
#   subcarrier-phase  174 values: neighbouring subcarriers, same antenna. The random phase cancels;
#                     a packet's timing error does not.
def csi_features(H: np.ndarray, kinds: Sequence[str]) -> np.ndarray:
    if set(kinds) - {"amplitude"} and not np.iscomplexobj(H):
        raise ValueError("Phase features need complex CSI, but this file holds real values.")
    parts = []
    for kind in kinds:
        if kind == "amplitude":
            parts.append(np.abs(H).astype(np.float32).reshape(len(H), -1))
        elif kind == "antenna-phase":
            parts.append(_cos_sin(H[:, 1:] * np.conj(H[:, :-1])))
        elif kind == "subcarrier-phase":
            parts.append(_cos_sin(H[:, :, 1:] * np.conj(H[:, :, :-1])))
        else:
            raise ValueError(f"Unknown feature kind: {kind}")
    return np.concatenate(parts, axis=1)


def load_conditions(
    data_dir: Path, max_packets_per_condition: Optional[int] = None, features: Sequence[str] = ("amplitude",),
) -> List[Condition]:
    mats = sorted(data_dir.rglob("*.mat"))
    matched = []
    for p in mats:
        if FILENAME_RE.search(p.name):
            matched.append(p)
    if not matched:
        raise FileNotFoundError(
            f"No Figshare files like loc_30deg_1m.mat were found under {data_dir}. "
            "Point --data-dir at the folder containing the 10 .mat files."
        )

    conditions: List[Condition] = []
    for p in matched:
        angle_label, angle_deg, distance_m = parse_file_metadata(p)
        H = canonical_csi(load_mat_array(p, max_packets_per_condition))[:max_packets_per_condition]
        X = csi_features(H, features)
        conditions.append(Condition(str(p), angle_label, angle_deg, distance_m, X))
        print(f"Loaded {p.name}: angle={angle_deg:g}, distance={distance_m:g}m, packets={len(X)}, shape={X.shape}")


    conditions.sort(key=lambda c: (0 if c.angle_deg == 30.0 else 1, c.distance_m))
    return conditions


def polar_xy(distance: float, angle_deg: float) -> Tuple[float, float]:
    rad = math.radians(angle_deg)
    return distance * math.cos(rad), distance * math.sin(rad)


def build_processed(conditions: List[Condition], mode: str, train_ratio: float) -> Dict[str, np.ndarray]:
    X_train, y_train, rp_train, rec_train = [], [], [], []
    X_test, y_test, rp_test, rec_test = [], [], [], []
    rp_coords_rows = []
    counts = {}
    records = []

    if mode == "mixed-coordinate":

        for rp_id, c in enumerate(conditions):
            rec_id = rp_id
            x, y = polar_xy(c.distance_m, c.angle_deg)
            n = len(c.X)
            n_train = max(1, int(round(n * train_ratio)))
            n_train = min(n_train, n - 1) if n > 1 else n
            tr, te = c.X[:n_train], c.X[n_train:]
            X_train.append(tr); y_train.append(np.tile([[x, y]], (len(tr), 1))); rp_train.append(np.full(len(tr), rp_id)); rec_train.append(np.full(len(tr), rec_id))
            if len(te):
                X_test.append(te); y_test.append(np.tile([[x, y]], (len(te), 1))); rp_test.append(np.full(len(te), rp_id)); rec_test.append(np.full(len(te), rec_id))
            rp_coords_rows.append([rp_id, x, y])
            counts[rp_id] = {"train": int(len(tr)), "test": int(len(te)), "angle_deg": c.angle_deg, "distance_m": c.distance_m}
            records.append({"rp_id": rp_id, "x": x, "y": y, "angle_deg": c.angle_deg, "distance_m": c.distance_m, "file": c.file})

    elif mode == "mixed-distance":

        distances = sorted({c.distance_m for c in conditions})
        dist_to_rp = {d: i for i, d in enumerate(distances)}
        for d, rp_id in dist_to_rp.items():
            rp_coords_rows.append([rp_id, d, 0.0])
            counts[rp_id] = {"train": 0, "test": 0, "distance_m": d}
            records.append({"rp_id": rp_id, "x": d, "y": 0.0, "distance_m": d, "file": "multiple angles"})
        for rec_id, c in enumerate(conditions):
            rp_id = dist_to_rp[c.distance_m]
            x, y = c.distance_m, 0.0
            n = len(c.X)
            n_train = max(1, int(round(n * train_ratio)))
            n_train = min(n_train, n - 1) if n > 1 else n
            tr, te = c.X[:n_train], c.X[n_train:]
            X_train.append(tr); y_train.append(np.tile([[x, y]], (len(tr), 1))); rp_train.append(np.full(len(tr), rp_id)); rec_train.append(np.full(len(tr), rec_id))
            if len(te):
                X_test.append(te); y_test.append(np.tile([[x, y]], (len(te), 1))); rp_test.append(np.full(len(te), rp_id)); rec_test.append(np.full(len(te), rec_id))
            counts[rp_id]["train"] += int(len(tr)); counts[rp_id]["test"] += int(len(te))

    elif mode in {"train30-testminus60", "trainminus60-test30"}:
        train_angle = 30.0 if mode == "train30-testminus60" else -60.0
        test_angle = -60.0 if mode == "train30-testminus60" else 30.0
        distances = sorted({c.distance_m for c in conditions})
        dist_to_rp = {d: i for i, d in enumerate(distances)}
        for d, rp_id in dist_to_rp.items():
            rp_coords_rows.append([rp_id, d, 0.0])
            counts[rp_id] = {"train": 0, "test": 0, "distance_m": d, "train_angle": train_angle, "test_angle": test_angle}
            records.append({"rp_id": rp_id, "x": d, "y": 0.0, "distance_m": d, "train_angle": train_angle, "test_angle": test_angle})
        for rec_id, c in enumerate(conditions):
            rp_id = dist_to_rp[c.distance_m]
            x, y = c.distance_m, 0.0
            if c.angle_deg == train_angle:
                X_train.append(c.X); y_train.append(np.tile([[x, y]], (len(c.X), 1))); rp_train.append(np.full(len(c.X), rp_id)); rec_train.append(np.full(len(c.X), rec_id))
                counts[rp_id]["train"] += int(len(c.X))
            elif c.angle_deg == test_angle:
                X_test.append(c.X); y_test.append(np.tile([[x, y]], (len(c.X), 1))); rp_test.append(np.full(len(c.X), rp_id)); rec_test.append(np.full(len(c.X), rec_id))
                counts[rp_id]["test"] += int(len(c.X))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if not X_train or not X_test:
        raise ValueError(f"Mode {mode} produced empty train or test data. Check files and mode.")

    X_train_raw = np.concatenate(X_train, axis=0)
    norm_stats = fit_minmax(X_train_raw)

    return {
        "X_train": apply_minmax(X_train_raw, norm_stats),
        "y_train": np.concatenate(y_train, axis=0).astype(np.float32),
        "rp_train": np.concatenate(rp_train, axis=0).astype(np.int64),
        "X_test": apply_minmax(np.concatenate(X_test, axis=0), norm_stats),
        "y_test": np.concatenate(y_test, axis=0).astype(np.float32),
        "rp_test": np.concatenate(rp_test, axis=0).astype(np.int64),
        "rec_train": np.concatenate(rec_train).astype(np.int64),
        "rec_test": np.concatenate(rec_test).astype(np.int64),
        "rp_coords": np.asarray(rp_coords_rows, dtype=np.float32),
        "counts": counts,
        "records": records,
        "norm_stats": norm_stats,
    }


def save_processed(bundle: Dict[str, np.ndarray], out_dir: Path, args: argparse.Namespace, conditions: List[Condition]) -> None:
    ensure_dir(out_dir)
    np.savez_compressed(
        out_dir / "processed_dataset.npz",
        X_train=bundle["X_train"],
        y_train=bundle["y_train"],
        rp_train=bundle["rp_train"],
        X_test=bundle["X_test"],
        y_test=bundle["y_test"],
        rp_test=bundle["rp_test"],
        rec_train=bundle["rec_train"],
        rec_test=bundle["rec_test"],
        rp_coords=bundle["rp_coords"],
        coord_unit=UNIT_METRES,
        features=np.asarray(args.features),
    )

    meta = {
        "source": "Figshare Intel 5300 device-to-device localisation dataset",
        "mode": args.mode,
        "data_dir": str(Path(args.data_dir).resolve()),
        "train_ratio": args.train_ratio,
        "max_packets_per_condition": args.max_packets_per_condition,
        "counts": bundle["counts"],
        "records": bundle["records"],
        "conditions": [
            {"file": c.file, "angle_deg": c.angle_deg, "distance_m": c.distance_m, "packets": int(len(c.X))}
            for c in conditions
        ],
        "features": args.features,
        "num_features": int(bundle["X_train"].shape[1]),
        "normalisation": "feature-wise min-max fitted on training split only",
        "norm_min": bundle["norm_stats"]["min"].tolist(),
        "norm_scale": bundle["norm_stats"]["scale"].tolist(),
    }
    save_json(out_dir / "prepare_meta.json", meta)

    with open(out_dir / "rp_metadata.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = sorted({k for row in bundle["records"] for k in row.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(bundle["records"])

    print(f"Saved processed dataset to {out_dir / 'processed_dataset.npz'}")
    print(f"Saved metadata to {out_dir / 'prepare_meta.json'}")
    print(f"Train packets: {len(bundle['X_train'])}")
    print(f"Test packets: {len(bundle['X_test'])}")
    print(f"RPs/classes: {len(bundle['rp_coords'])}")


def export_raw_layout(conditions: List[Condition], raw_root: Path, max_packets_per_condition: Optional[int] = None) -> None:
    # Never delete here: a mistyped path could otherwise wipe an unrelated folder.
    if raw_root.exists() and any(raw_root.iterdir()):
        raise SystemExit(f"--export-raw-root {raw_root} is not empty. Choose a new folder or empty it yourself.")
    ensure_dir(raw_root)
    for c in conditions:
        x, y = polar_xy(c.distance_m, c.angle_deg)
        folder = raw_root / f"x_{x:.3f}_y_{y:.3f}_ang_{int(c.angle_deg)}_d_{int(c.distance_m)}m"
        ensure_dir(folder)
        X = c.X[:max_packets_per_condition] if max_packets_per_condition else c.X
        np.save(folder / "amplitude.npy", X.astype(np.float32))
    print(f"Exported raw-folder layout to {raw_root}")


# Command-line entry point.
def main() -> None:
    p = argparse.ArgumentParser(description="Prepare Figshare Intel 5300 CSI dataset for existing localisation scripts")
    p.add_argument("--data-dir", required=True, help="Folder containing the 10 loc_*.mat files")
    p.add_argument("--out-dir", required=True, help="Output folder for processed_dataset.npz")
    p.add_argument(
        "--mode",
        default="mixed-coordinate",
        choices=["mixed-coordinate", "mixed-distance", "train30-testminus60", "trainminus60-test30"],
        help="Experiment split/label mode",
    )
    p.add_argument("--train-ratio", type=float, default=0.8, help="Within-condition train ratio for mixed modes")
    p.add_argument("--max-packets-per-condition", type=int, default=None, help="Optional cap for quick experiments")
    p.add_argument("--features", nargs="+", choices=FEATURE_KINDS, default=["amplitude"],
                   help="CSI features per packet. The phase kinds are differences between antennas or subcarriers")
    p.add_argument("--export-raw-root", default=None, help="Optional folder to export x_*_y_* .npy layout")
    args = p.parse_args()
    if args.export_raw_root and args.features != ["amplitude"]:
        p.error("--export-raw-root writes amplitudes, so use it with --features amplitude only")

    conditions = load_conditions(Path(args.data_dir), args.max_packets_per_condition, args.features)
    if args.export_raw_root:
        export_raw_layout(conditions, Path(args.export_raw_root), max_packets_per_condition=args.max_packets_per_condition)
    bundle = build_processed(conditions, args.mode, args.train_ratio)
    save_processed(bundle, Path(args.out_dir), args, conditions)


if __name__ == "__main__":
    main()

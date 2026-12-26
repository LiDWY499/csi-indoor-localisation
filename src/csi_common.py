from __future__ import annotations

# Helpers shared by every script: cleaning, scaling, windowing, splitting, metrics.
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Coordinates are either real metres or unscaled survey-grid indices.
UNIT_METRES = "m"
UNIT_GRID = "grid"


# ---------------------------------------------------------------- files

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def save_predictions_csv(path: Path, rows: Sequence[Dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# Lightweight terminal progress display.
class ProgressBar:
    def __init__(self, total: int, desc: str = "Progress", width: int = 30, enabled: bool = True):
        self.total = max(int(total), 1)
        self.desc = desc
        self.width = width
        self.enabled = enabled
        self.start_time: Optional[float] = None
        self.last_len = 0

    def _format_time(self, seconds: float) -> str:
        m, s = divmod(max(0, int(seconds)), 60)
        h, m = divmod(m, 60)
        return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    def start(self) -> None:
        if self.enabled:
            self.start_time = time.time()
            self.update(0)

    def update(self, n: int, extra: str = "") -> None:
        if not self.enabled:
            return
        if self.start_time is None:
            self.start_time = time.time()
        n = min(max(int(n), 0), self.total)
        frac = n / self.total
        filled = int(self.width * frac)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.time() - self.start_time
        rate = n / elapsed if elapsed > 0 else 0.0
        eta = (self.total - n) / rate if rate > 0 else 0.0
        msg = f"\r{self.desc} [{bar}] {n}/{self.total} ({frac*100:5.1f}%) elapsed {self._format_time(elapsed)} eta {self._format_time(eta)}"
        if extra:
            msg += f" | {extra}"
        print(msg + " " * max(0, self.last_len - len(msg)), end="", flush=True)
        self.last_len = len(msg)

    def close(self, extra: str = "") -> None:
        if self.enabled:
            self.update(self.total, extra=extra)
            print(flush=True)


# ---------------------------------------------------------------- cleaning and scaling

# Last-resort guard for model inputs. Raw CSI should go through fit_minmax/apply_minmax.
def sanitise_numeric_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


# Non-finite values must not reach min/max: one -inf turns the whole feature into NaN.
# The Lab files contain -inf (log of a zero amplitude), so those map to the feature minimum.
def _fill_nonfinite(X: np.ndarray, min_v: np.ndarray, max_v: np.ndarray) -> np.ndarray:
    if np.isfinite(X).all():
        return X
    X = np.where(np.isnan(X) | np.isneginf(X), min_v, X)
    return np.where(np.isposinf(X), max_v, X)


# Fit feature-wise min-max scaling. Call on training data only.
def fit_minmax(X: np.ndarray, eps: float = 1e-8) -> Dict[str, np.ndarray]:
    X = np.asarray(X, dtype=np.float32)
    finite = np.isfinite(X)
    if finite.all():
        min_v, max_v = X.min(axis=0), X.max(axis=0)
    else:
        min_v = np.where(finite, X, np.inf).min(axis=0)
        max_v = np.where(finite, X, -np.inf).max(axis=0)
        dead = ~finite.any(axis=0)
        min_v[dead] = max_v[dead] = 0.0
    scale = max_v - min_v
    # A constant feature carries no information; scale 1 stops test values exploding.
    scale = np.where(scale < eps, 1.0, scale)
    return {"min": min_v.astype(np.float32), "scale": scale.astype(np.float32)}


def apply_minmax(X: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    X = _fill_nonfinite(X, stats["min"], stats["min"] + stats["scale"])
    return ((X - stats["min"]) / stats["scale"]).astype(np.float32)


# ---------------------------------------------------------------- processed_dataset.npz

def load_processed(path: Path) -> Dict:
    with np.load(path) as d:
        files = set(d.files)
        out = {
            "X_train": d["X_train"].astype(np.float32),
            "y_train": d["y_train"].astype(np.float32),
            "rp_train": d["rp_train"].astype(np.int64),
            "X_test": d["X_test"].astype(np.float32),
            "y_test": d["y_test"].astype(np.float32),
            "rp_test": d["rp_test"].astype(np.int64),
        }
        # Recording ids stop a window from spanning two recordings of one class.
        out["rec_train"] = d["rec_train"].astype(np.int64) if "rec_train" in files else out["rp_train"]
        out["rec_test"] = d["rec_test"].astype(np.int64) if "rec_test" in files else out["rp_test"]
        out["rp_coords"] = {int(r[0]): np.array([r[1], r[2]], dtype=np.float32) for r in d["rp_coords"]}
        out["features"] = [str(f) for f in d["features"]] if "features" in files else ["amplitude"]
        if "coord_unit" in files:
            out["coord_unit"] = str(d["coord_unit"])
        else:
            out["coord_unit"] = UNIT_GRID
            print(
                f"[WARN] {path} predates coordinate units, so errors are labelled '{UNIT_GRID}'. "
                "Re-run the prepare step to record the real unit."
            )
    for name in ("X_train", "X_test"):
        bad = int((~np.isfinite(out[name])).sum())
        if bad:
            raise ValueError(
                f"{name} in {path} contains {bad} non-finite values, so those features are unusable. "
                "Re-run the prepare step with the current scripts."
            )
    return out


# ---------------------------------------------------------------- windows and splits

def chunk_array(X: np.ndarray, chunk_size: int) -> List[np.ndarray]:
    step = max(int(chunk_size), 1)
    return [X[i:i + step] for i in range(0, len(X), step)]


# Group packets into fixed-size windows. Short tails are zero-padded; lengths reports real packets.
def build_windows(
    X: np.ndarray,
    rp: np.ndarray,
    y: np.ndarray,
    window_size: int,
    rec: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = sanitise_numeric_array(X)
    rec = rp if rec is None else rec
    keys = np.stack([rp, rec], axis=1)
    windows, labels, coords, recs, lengths = [], [], [], [], []
    for rp_id, rec_id in np.unique(keys, axis=0):
        mask = (rp == rp_id) & (rec == rec_id)
        for wX, wy in zip(chunk_array(X[mask], window_size), chunk_array(y[mask], window_size)):
            lengths.append(len(wX))
            if len(wX) < window_size:
                pad = np.zeros((window_size - len(wX), X.shape[1]), dtype=np.float32)
                wX = np.concatenate([wX, pad], axis=0)
            windows.append(wX)
            labels.append(int(rp_id))
            coords.append(wy[0])
            recs.append(int(rec_id))
    return (
        np.stack(windows).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
        np.stack(coords).astype(np.float32),
        np.asarray(recs, dtype=np.int64),
        np.asarray(lengths, dtype=np.int64),
    )


# A short hash of a prepared dataset. Saved with results, so that a rerun never mixes them with results from
# another file that has since been written to the same path.
def data_fingerprint(d: Dict) -> str:
    h = hashlib.sha1()
    for key in ("X_train", "rp_train", "X_test", "rp_test"):
        h.update(np.ascontiguousarray(d[key]).tobytes())
    return h.hexdigest()[:16]


# Choose validation windows from the training windows.
#   block  - the last part of each recording, so validation is later in time than training
#   random - windows drawn from anywhere, next to near-identical training windows
def split_train_val(
    labels: np.ndarray, recs: np.ndarray, val_ratio: float, mode: str = "block", seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    if mode not in {"block", "random"}:
        raise ValueError(f"Unknown validation split: {mode}")
    rng = np.random.RandomState(seed)
    groups = np.stack([labels, recs], axis=1) if mode == "block" else labels[:, None]
    train_idx, val_idx = [], []
    for g in np.unique(groups, axis=0):
        idx = np.where((groups == g).all(axis=1))[0]
        n_val = min(max(1, int(round(len(idx) * val_ratio))), len(idx) - 1) if len(idx) > 1 else 0
        if mode == "random":
            rng.shuffle(idx)
            val_idx.extend(idx[:n_val])
            train_idx.extend(idx[n_val:])
        else:
            cut = len(idx) - n_val
            train_idx.extend(idx[:cut])
            val_idx.extend(idx[cut:])
    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


# ---------------------------------------------------------------- predictions and metrics

# Turn class probabilities (N x C) into coordinates. classes[i] is the RP id of column i.
def posteriors_to_xy(
    probs: np.ndarray,
    classes: Sequence[int],
    rp_coords: Dict[int, np.ndarray],
    aggregation: str = "argmax",
    top_k: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs = np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    total = probs.sum(axis=1, keepdims=True)
    probs = np.where(total > 0, probs / np.where(total > 0, total, 1.0), 1.0 / probs.shape[1])
    classes = np.asarray(classes, dtype=np.int64)
    coords = np.stack([rp_coords[int(c)] for c in classes]).astype(np.float64)
    best = probs.argmax(axis=1)
    if aggregation == "argmax":
        xy, top_prob = coords[best], probs.max(axis=1)
    elif aggregation == "weighted":
        weights = probs
        if top_k is not None and 0 < top_k < probs.shape[1]:
            drop = np.argsort(-probs, axis=1, kind="stable")[:, top_k:]
            weights = probs.copy()
            np.put_along_axis(weights, drop, 0.0, axis=1)
            weights = weights / weights.sum(axis=1, keepdims=True)
        xy, top_prob = weights @ coords, weights.max(axis=1)
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    return xy.astype(np.float32), classes[best], top_prob


def localisation_metrics(true_xy: np.ndarray, pred_xy: np.ndarray, unit: str) -> Dict:
    errors = np.linalg.norm(np.asarray(pred_xy) - np.asarray(true_xy), axis=1).astype(np.float32)
    if len(errors) == 0:
        raise ValueError("No localisation estimates were produced.")
    if not np.isfinite(errors).all():
        raise ValueError(f"{int((~np.isfinite(errors)).sum())} localisation errors are non-finite.")
    return {
        "num_estimates": int(len(errors)),
        "coord_unit": unit,
        f"mean_error_{unit}": float(np.mean(errors)),
        f"median_error_{unit}": float(np.median(errors)),
        f"p90_error_{unit}": float(np.percentile(errors, 90)),
        f"within_1{unit}": float(np.mean(errors <= 1.0)),
        f"within_2{unit}": float(np.mean(errors <= 2.0)),
        f"within_3{unit}": float(np.mean(errors <= 3.0)),
    }


def classification_metrics(true_rp: np.ndarray, pred_rp: np.ndarray) -> Dict:
    from sklearn.metrics import f1_score

    return {
        "classification_accuracy_windowed": float((true_rp == pred_rp).mean()),
        "macro_f1_windowed": float(f1_score(true_rp, pred_rp, average="macro", zero_division=0)),
        "weighted_f1_windowed": float(f1_score(true_rp, pred_rp, average="weighted", zero_division=0)),
    }


def prediction_rows(
    true_xy: np.ndarray, pred_xy: np.ndarray, true_rp: np.ndarray, pred_rp: np.ndarray,
    top_prob: np.ndarray, num_packets: np.ndarray, unit: str,
) -> List[Dict]:
    errors = np.linalg.norm(pred_xy - true_xy, axis=1)
    return [
        {
            "true_x": float(true_xy[i, 0]), "true_y": float(true_xy[i, 1]),
            "pred_x": float(pred_xy[i, 0]), "pred_y": float(pred_xy[i, 1]),
            f"error_{unit}": float(errors[i]),
            "true_rp": int(true_rp[i]), "top_rp": int(pred_rp[i]), "top_prob": float(top_prob[i]),
            "window_idx": i, "num_packets": int(num_packets[i]),
        }
        for i in range(len(errors))
    ]

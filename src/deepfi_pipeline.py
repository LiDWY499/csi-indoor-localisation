


from __future__ import annotations

# Full CSI localisation pipeline with DeepFi-style and classical baselines.
import argparse
import json
import pickle
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from csi_common import (
    UNIT_GRID, UNIT_METRES, ProgressBar, apply_minmax, chunk_array, ensure_dir, fit_minmax, load_processed,
    localisation_metrics, sanitise_numeric_array, save_json, save_predictions_csv,
)

try:
    import scipy.io as sio
except Exception:
    sio = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception as e:
    print("PyTorch is required. Install with: pip install torch", file=sys.stderr)
    raise

try:
    import joblib
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.pipeline import Pipeline as SkPipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, SVR
except Exception:
    joblib = None
    RandomForestClassifier = RandomForestRegressor = None
    accuracy_score = classification_report = None
    MultiOutputRegressor = None
    KNeighborsClassifier = KNeighborsRegressor = None
    SkPipeline = None
    StandardScaler = None
    SVC = SVR = None

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def save_pickle(obj, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_coords_from_name(name: str) -> Tuple[float, float]:
    patterns = [
        r"x[_\-]?(-?\d+(?:\.\d+)?)_?y[_\-]?(-?\d+(?:\.\d+)?)",
        r"(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)",
    ]
    for p in patterns:
        m = re.search(p, name)
        if m:
            return float(m.group(1)), float(m.group(2))
    raise ValueError(
        f"Could not parse coordinates from folder/file name: {name}. Use a name like x_0.0_y_1.2"
    )


def complex_to_amplitude(arr: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(arr):
        arr = np.abs(arr)
    return arr.astype(np.float32)


def _find_first_matching_key(d: Dict, keys: Sequence[str]) -> Optional[str]:
    for k in keys:
        if k in d:
            return k
    lower_map = {str(k).lower(): k for k in d.keys()}
    for k in keys:
        if k.lower() in lower_map:
            return lower_map[k.lower()]
    return None


def _amplitude_from_any_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    arr = complex_to_amplitude(arr)

    if arr.ndim == 2:
        if arr.shape[1] == 90:
            return arr
        if arr.shape[0] == 90:
            return arr.T

    if arr.ndim == 3:
        if arr.shape[1:] == (3, 30):
            return arr.reshape(arr.shape[0], 90)
        if arr.shape[1:] == (30, 3):
            return np.transpose(arr, (0, 2, 1)).reshape(arr.shape[0], 90)
        if arr.shape[:2] == (3, 30):
            return np.transpose(arr, (2, 0, 1)).reshape(arr.shape[2], 90)
        if arr.shape[:2] == (30, 3):
            return np.transpose(arr, (2, 1, 0)).reshape(arr.shape[2], 90)

    raise ValueError(f"Unsupported CSI/amplitude shape: {arr.shape}")


def load_from_mat(path: Path) -> np.ndarray:
    if sio is None:
        raise RuntimeError("scipy is required to read .mat files")
    mat = sio.loadmat(path)
    key = _find_first_matching_key(mat, ["csi", "amp", "amplitude", "data", "X"])
    if key is None:
        keys = [k for k in mat.keys() if not k.startswith("__")]
        if len(keys) == 1:
            key = keys[0]
        else:
            raise ValueError(f"Could not find CSI array in MAT file {path}; keys={keys}")
    return _amplitude_from_any_array(mat[key])


def load_from_npy(path: Path) -> np.ndarray:
    arr = np.load(path, allow_pickle=True)
    return _amplitude_from_any_array(arr)


def load_from_npz(path: Path) -> np.ndarray:
    npz = np.load(path, allow_pickle=True)
    key = None
    for candidate in ["csi", "amp", "amplitude", "data", "X"]:
        if candidate in npz:
            key = candidate
            break
    if key is None:
        if len(npz.files) == 1:
            key = npz.files[0]
        else:
            raise ValueError(f"Could not find CSI array in NPZ file {path}; keys={npz.files}")
    return _amplitude_from_any_array(npz[key])


def load_from_csv(path: Path) -> np.ndarray:
    def is_number(text: str) -> bool:
        try:
            float(text)
            return True
        except ValueError:
            return False

    with open(path, encoding="utf-8") as f:
        first = f.readline().strip().split(",")
    if all(is_number(cell) for cell in first):      # no header line: every row is a packet
        return _amplitude_from_any_array(np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2))
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.dtype.names is not None:
        numeric_cols = []
        for name in data.dtype.names:
            lname = name.lower()
            if lname in {"x", "y", "label", "rp", "rp_id", "sample", "sample_id"}:
                continue
            col = np.asarray(data[name], dtype=np.float32)
            numeric_cols.append(col)
        X = np.stack(numeric_cols, axis=1)
    else:
        raw = np.genfromtxt(path, delimiter=",", dtype=np.float32)
        X = raw
    return _amplitude_from_any_array(X)


def load_csi_file(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".mat":
        return load_from_mat(path)
    if suffix == ".npy":
        return load_from_npy(path)
    if suffix == ".npz":
        return load_from_npz(path)
    if suffix == ".csv":
        return load_from_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


@dataclass
class RPData:
    rp_id: int
    x: float
    y: float
    packets: np.ndarray
    # Recording id of each packet, unique across the dataset (one per source file).
    recs: np.ndarray


def discover_rp_dirs(raw_root: Path) -> List[Path]:
    dirs = [p for p in raw_root.iterdir() if p.is_dir()]
    if dirs:
        return sorted(dirs)
    raise ValueError(f"No reference-point directories found in {raw_root}. Expected subfolders like x_0.0_y_0.0")


def load_raw_dataset(raw_root: Path, max_packets_per_rp: Optional[int] = None) -> List[RPData]:
    rp_dirs = discover_rp_dirs(raw_root)
    rps: List[RPData] = []
    next_rec = 0

    for rp_id, rp_dir in enumerate(rp_dirs):
        x, y = parse_coords_from_name(rp_dir.name)
        chunks, rec_chunks = [], []
        for f in sorted(rp_dir.rglob("*")):
            if not f.is_file():
                continue
            if f.suffix.lower() not in {".mat", ".npy", ".npz", ".csv"}:
                continue
            try:
                arr = load_csi_file(f)
            except Exception as e:
                print(f"[WARN] Skipping {f}: {e}")
                continue
            if arr.size == 0:
                continue
            chunks.append(arr)
            rec_chunks.append(np.full(len(arr), next_rec, dtype=np.int64))
            next_rec += 1
        if not chunks:
            raise ValueError(f"No readable CSI files found in {rp_dir}")
        packets = np.concatenate(chunks, axis=0)
        recs = np.concatenate(rec_chunks)
        if max_packets_per_rp is not None and packets.shape[0] > max_packets_per_rp:
            packets, recs = packets[:max_packets_per_rp], recs[:max_packets_per_rp]
        rps.append(RPData(rp_id=rp_id, x=x, y=y, packets=packets, recs=recs))
    return rps


def split_train_test_by_packet(rps: List[RPData], train_ratio: float = 0.8) -> Dict[str, np.ndarray]:
    X_train, y_train, rp_train, rec_train = [], [], [], []
    X_test, y_test, rp_test, rec_test = [], [], [], []
    counts = {}

    for rp in rps:
        packets = rp.packets
        n = packets.shape[0]
        n_train = max(1, int(round(n * train_ratio)))
        n_train = min(n_train, n - 1) if n > 1 else n

        train = packets[:n_train]
        test = packets[n_train:] if n > 1 else packets[:0]

        X_train.append(train)
        y_train.append(np.tile(np.array([[rp.x, rp.y]], dtype=np.float32), (train.shape[0], 1)))
        rp_train.append(np.full((train.shape[0],), rp.rp_id, dtype=np.int64))
        rec_train.append(rp.recs[:n_train])

        if len(test) > 0:
            X_test.append(test)
            y_test.append(np.tile(np.array([[rp.x, rp.y]], dtype=np.float32), (test.shape[0], 1)))
            rp_test.append(np.full((test.shape[0],), rp.rp_id, dtype=np.int64))
            rec_test.append(rp.recs[n_train:])

        counts[rp.rp_id] = {"train": int(train.shape[0]), "test": int(test.shape[0])}

    result = {
        "X_train": np.concatenate(X_train, axis=0).astype(np.float32),
        "y_train": np.concatenate(y_train, axis=0).astype(np.float32),
        "rp_train": np.concatenate(rp_train, axis=0).astype(np.int64),
        "rec_train": np.concatenate(rec_train).astype(np.int64),
        "rp_coords": np.array([[rp.rp_id, rp.x, rp.y] for rp in rps], dtype=np.float32),
        "counts": counts,
    }
    if X_test:
        result["X_test"] = np.concatenate(X_test, axis=0).astype(np.float32)
        result["y_test"] = np.concatenate(y_test, axis=0).astype(np.float32)
        result["rp_test"] = np.concatenate(rp_test, axis=0).astype(np.int64)
        result["rec_test"] = np.concatenate(rec_test).astype(np.int64)
    else:
        result["X_test"] = np.zeros((0, 90), dtype=np.float32)
        result["y_test"] = np.zeros((0, 2), dtype=np.float32)
        result["rp_test"] = np.zeros((0,), dtype=np.int64)
        result["rec_test"] = np.zeros((0,), dtype=np.int64)
    return result


# Autoencoder used for DeepFi-style reconstruction matching.
class DeepFiAutoencoder(nn.Module):
    def __init__(self, input_dim: int = 90, hidden_dims: Sequence[int] = (500, 300, 150, 50)):
        super().__init__()
        h1, h2, h3, h4 = hidden_dims
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.Sigmoid(),
            nn.Linear(h1, h2),
            nn.Sigmoid(),
            nn.Linear(h2, h3),
            nn.Sigmoid(),
            nn.Linear(h3, h4),
            nn.Sigmoid(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(h4, h3),
            nn.Sigmoid(),
            nn.Linear(h3, h2),
            nn.Sigmoid(),
            nn.Linear(h2, h1),
            nn.Sigmoid(),
            nn.Linear(h1, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def reconstruct(self, x):
        return self.forward(x)


def train_one_rp_model(X: np.ndarray, hidden_dims: Sequence[int], epochs: int, batch_size: int, lr: float, noise_std: float, device: torch.device):
    model = DeepFiAutoencoder(input_dim=X.shape[1], hidden_dims=hidden_dims).to(device)
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    history = {"loss": []}

    for _ in range(epochs):
        model.train()
        losses = []
        for (xb,) in loader:
            xb = xb.to(device)
            noisy = xb
            if noise_std > 0:
                noisy = torch.clamp(xb + noise_std * torch.randn_like(xb), 0.0, 1.0)
            recon = model(noisy)
            loss = criterion(recon, xb)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss encountered. Check dataset for NaN/Inf values.")
            optim.zero_grad()
            loss.backward()
            optim.step()
            losses.append(loss.item())
        history["loss"].append(float(np.mean(losses)))
    return model, history


# Score of each reference point for one window, from its reconstruction errors (reference points x packets).
# One scale serves all points. The submitted version divided each point's errors by their own spread, which
# cancelled the size of the error: a point that reconstructed the window badly could outscore one that
# reconstructed it well, and a window of one packet scored zero everywhere.
def window_likelihoods(errors: np.ndarray, lambda_sigma: float) -> np.ndarray:
    errors = sanitise_numeric_array(np.atleast_2d(errors))
    sigma = max(float(np.std(errors)), 1e-6)
    vals = sanitise_numeric_array(np.exp(-errors / max(float(lambda_sigma) * sigma, 1e-6)))
    return vals.mean(axis=1)


def localise_packet_window(packet_window: np.ndarray, rp_models: Dict[int, DeepFiAutoencoder], rp_coords: Dict[int, np.ndarray], device: torch.device, lambda_sigma: float = 1.0, top_k: Optional[int] = None) -> Dict:
    x_t = torch.tensor(packet_window, dtype=torch.float32, device=device)
    errors = []
    with torch.no_grad():
        for model in rp_models.values():
            model.eval()
            recon = model.reconstruct(x_t).cpu().numpy()
            recon = sanitise_numeric_array(recon)
            errors.append(np.linalg.norm(sanitise_numeric_array(packet_window) - recon, axis=1))
    scores = list(zip(rp_models, window_likelihoods(np.stack(errors), lambda_sigma)))

    probs = np.array([p for _, p in scores], dtype=np.float64)
    if not np.isfinite(probs).all() or probs.sum() <= 0:
        probs = np.ones_like(probs) / len(probs)
    else:
        probs = probs / probs.sum()

    rp_ids = [rp_id for rp_id, _ in scores]
    if top_k is not None and top_k < len(rp_ids):
        order = np.argsort(probs)[::-1][:top_k]
        rp_ids = [rp_ids[i] for i in order]
        probs = probs[order]
        probs = probs / probs.sum()

    coords = np.stack([rp_coords[rp_id] for rp_id in rp_ids], axis=0)
    pred_xy = (coords * probs[:, None]).sum(axis=0)
    best_idx = int(np.argmax(probs))
    if not np.isfinite(pred_xy).all():
        pred_xy = coords[best_idx].astype(np.float32)
    return {
        "pred_xy": pred_xy.astype(np.float32),
        "top_rp_id": int(rp_ids[best_idx]),
        "top_prob": float(probs[best_idx]),
        "posterior": {int(rp_ids[i]): float(probs[i]) for i in range(len(rp_ids))},
    }


# CLI: prepare raw CSI files into processed_dataset.npz.
def cmd_prepare(args):
    raw_root = Path(args.raw_root)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    rps = load_raw_dataset(raw_root, max_packets_per_rp=args.max_packets_per_rp)
    # Folder names hold survey-grid indices. They only become metres once the spacing is known.
    coord_unit = UNIT_GRID
    if args.grid_spacing_m is not None:
        coord_unit = UNIT_METRES
        for rp in rps:
            rp.x *= args.grid_spacing_m
            rp.y *= args.grid_spacing_m
    split = split_train_test_by_packet(rps, train_ratio=args.train_ratio)

    n_bad = int(sum((~np.isfinite(rp.packets)).sum() for rp in rps))
    if n_bad:
        print(f"[INFO] {n_bad} non-finite CSI values found; each is set to its feature's training minimum (or maximum for +inf).")
    norm_stats = fit_minmax(split["X_train"])
    X_train = apply_minmax(split["X_train"], norm_stats)
    X_test = apply_minmax(split["X_test"], norm_stats)

    meta = {
        "rp_coords": split["rp_coords"],
        "counts": split["counts"],
        "norm_stats": norm_stats,
        "train_ratio": args.train_ratio,
        "coord_unit": coord_unit,
        "grid_spacing_m": args.grid_spacing_m,
        "raw_root": str(raw_root.resolve()),
    }

    np.savez_compressed(
        out_dir / "processed_dataset.npz",
        X_train=X_train,
        y_train=split["y_train"],
        rp_train=split["rp_train"],
        X_test=X_test,
        y_test=split["y_test"],
        rp_test=split["rp_test"],
        rec_train=split["rec_train"],
        rec_test=split["rec_test"],
        rp_coords=split["rp_coords"],
        coord_unit=coord_unit,
    )
    save_pickle(meta, out_dir / "prepare_meta.pkl")
    print(f"Saved processed dataset to {out_dir / 'processed_dataset.npz'}")
    print(f"Reference points: {len(rps)} | coordinates in: {coord_unit}")
    print(f"Train packets: {len(X_train)}")
    print(f"Test packets: {len(X_test)}")


# CLI: train the selected model.
def cmd_train(args):
    proc_path = Path(args.processed)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "models")

    data = load_processed(proc_path)
    X_train, rp_train, rp_coords = data["X_train"], data["rp_train"], data["rp_coords"]
    hidden_dims = tuple(args.hidden_dims)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    model_index = []
    for rp_id in sorted(set(rp_train.tolist())):
        X_rp = X_train[rp_train == rp_id]
        if len(X_rp) == 0:
            continue
        print(f"Training RP {rp_id} with {len(X_rp)} packets...")
        model, hist = train_one_rp_model(X_rp, hidden_dims, args.epochs, args.batch_size, args.lr, args.noise_std, device)
        save_path = out_dir / "models" / f"rp_{rp_id}.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "hidden_dims": hidden_dims,
            "rp_id": int(rp_id),
            "coord": rp_coords[rp_id],
        }, save_path)
        model_index.append({
            "rp_id": int(rp_id),
            "path": str(save_path.resolve()),
            "coord": rp_coords[rp_id].tolist(),
            "final_loss": hist["loss"][-1],
        })

    train_meta = {
        "processed_path": str(proc_path.resolve()),
        "hidden_dims": hidden_dims,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "noise_std": args.noise_std,
        "model_index": model_index,
    }
    save_pickle(train_meta, out_dir / "train_meta.pkl")
    print(f"Saved {len(model_index)} RP models into {out_dir / 'models'}")


def load_trained_models(model_dir: Path, device: torch.device):
    rp_models = {}
    rp_coords = {}
    for model_file in sorted((model_dir / "models").glob("rp_*.pt")):
        obj = torch.load(model_file, map_location=device, weights_only=False)
        model = DeepFiAutoencoder(input_dim=90, hidden_dims=obj["hidden_dims"]).to(device)
        model.load_state_dict(obj["state_dict"])
        model.eval()
        rp_id = int(obj["rp_id"])
        rp_models[rp_id] = model
        rp_coords[rp_id] = np.array(obj["coord"], dtype=np.float32)
    if not rp_models:
        raise ValueError(f"No models found in {model_dir / 'models'}")
    return rp_models, rp_coords


# CLI: evaluate a trained model and save metrics.
def cmd_evaluate(args):
    proc = load_processed(Path(args.processed))
    X_test, y_test, rp_test, unit = proc["X_test"], proc["y_test"], proc["rp_test"], proc["coord_unit"]
    rec_test = proc["rec_test"]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    rp_models, rp_coords = load_trained_models(Path(args.model_dir), device)

    unique_rps = sorted(set(rp_test.tolist()))
    total_windows = 0
    rp_window_counts = {}
    for rp_id in unique_rps:
        mask = rp_test == rp_id
        count = sum(len(chunk_array(X_test[mask][rec_test[mask] == r], args.window_size)) for r in np.unique(rec_test[mask]))
        rp_window_counts[rp_id] = count
        total_windows += count

    pred_rows = []
    progress = ProgressBar(total_windows, desc="Evaluating", enabled=not args.no_progress)
    progress.start()
    done = 0

    for rp_idx, rp_id in enumerate(unique_rps, start=1):
        mask = rp_test == rp_id
        # Windows stay inside one recording, as in the other scripts.
        windows, y_windows = [], []
        for r in np.unique(rec_test[mask]):
            sel = mask & (rec_test == r)
            windows += chunk_array(X_test[sel], args.window_size)
            y_windows += chunk_array(y_test[sel], args.window_size)

        for window_idx, (wX, wy) in enumerate(zip(windows, y_windows), start=1):
            result = localise_packet_window(wX, rp_models, rp_coords, device, lambda_sigma=args.lambda_sigma, top_k=args.top_k)
            true_xy = wy[0]
            pred_xy = result["pred_xy"]
            err = float(np.linalg.norm(pred_xy - true_xy))
            pred_rows.append({
                "true_x": float(true_xy[0]),
                "true_y": float(true_xy[1]),
                "pred_x": float(pred_xy[0]),
                "pred_y": float(pred_xy[1]),
                f"error_{unit}": err,
                "true_rp": int(rp_id),
                "top_rp": int(result["top_rp_id"]),
                "top_prob": float(result["top_prob"]),
                "window_idx": int(window_idx - 1),
                "num_packets": int(len(wX)),
            })
            done += 1
            progress.update(done, extra=f"RP {rp_idx}/{len(unique_rps)} (id={rp_id}) | window {window_idx}/{rp_window_counts[rp_id]}")

    progress.close(extra="done")

    if not pred_rows:
        raise ValueError("No test windows were produced. Check your processed dataset split.")

    metrics = localisation_metrics(
        np.array([[r["true_x"], r["true_y"]] for r in pred_rows]), np.array([[r["pred_x"], r["pred_y"]] for r in pred_rows]), unit
    )
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    save_json(out_dir / "metrics.json", metrics)
    save_predictions_csv(out_dir / "predictions.csv", pred_rows)

    print(json.dumps(metrics, indent=2))
    print(f"Saved predictions to {out_dir / 'predictions.csv'}")
    print(f"Saved metrics to {out_dir / 'metrics.json'}")


def cmd_predict(args):
    input_path = Path(args.input)
    out_csv = Path(args.out)

    if input_path.suffix.lower() == ".npz":
        arr = np.load(input_path, allow_pickle=True)
        key = "X" if "X" in arr else arr.files[0]
        X = _amplitude_from_any_array(arr[key])
    else:
        X = load_csi_file(input_path)

    prepare_meta = load_pickle(Path(args.prepare_meta))
    X = apply_minmax(X, prepare_meta["norm_stats"])

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    rp_models, rp_coords = load_trained_models(Path(args.model_dir), device)

    windows = chunk_array(X, args.window_size)
    rows = []
    for i, w in enumerate(windows):
        result = localise_packet_window(w, rp_models, rp_coords, device, lambda_sigma=args.lambda_sigma, top_k=args.top_k)
        rows.append({
            "window_idx": i,
            "num_packets": len(w),
            "pred_x": float(result["pred_xy"][0]),
            "pred_y": float(result["pred_xy"][1]),
            "top_rp": int(result["top_rp_id"]),
            "top_prob": float(result["top_prob"]),
        })

    ensure_dir(out_csv.parent)
    save_predictions_csv(out_csv, rows)
    print(f"Saved predictions to {out_csv}")


def _require_sklearn_baselines():
    if joblib is None or SkPipeline is None:
        raise RuntimeError(
            "Classical baselines require scikit-learn and joblib. Install with: pip install scikit-learn joblib"
        )


def build_classification_models(args) -> Dict[str, object]:
    _require_sklearn_baselines()
    return {
        "knn": SkPipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=args.knn_k, weights=args.knn_weights)),
        ]),
        "svm": SkPipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(C=args.svm_c, kernel=args.svm_kernel, gamma=args.svm_gamma, random_state=SEED)),
        ]),
        "rf": RandomForestClassifier(
            n_estimators=args.rf_trees,
            max_depth=args.rf_max_depth,
            min_samples_leaf=args.rf_min_samples_leaf,
            n_jobs=args.jobs,
            random_state=SEED,
        ),
    }


def build_regression_models(args) -> Dict[str, object]:
    _require_sklearn_baselines()
    return {
        "knn": SkPipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsRegressor(n_neighbors=args.knn_k, weights=args.knn_weights)),
        ]),
        "svm": SkPipeline([
            ("scaler", StandardScaler()),
            ("model", MultiOutputRegressor(SVR(C=args.svm_c, kernel=args.svm_kernel, gamma=args.svm_gamma), n_jobs=args.jobs)),
        ]),
        "rf": RandomForestRegressor(
            n_estimators=args.rf_trees,
            max_depth=args.rf_max_depth,
            min_samples_leaf=args.rf_min_samples_leaf,
            n_jobs=args.jobs,
            random_state=SEED,
        ),
    }


def rp_labels_to_xy(labels: np.ndarray, rp_coords: Dict[int, np.ndarray]) -> np.ndarray:
    return np.stack([rp_coords[int(lbl)] for lbl in labels], axis=0).astype(np.float32)


def print_baseline_result(name: str, metrics: Dict[str, float], task: str) -> None:
    u = metrics["coord_unit"]
    bits = [
        f"mean={metrics[f'mean_error_{u}']:.4f} {u}",
        f"median={metrics[f'median_error_{u}']:.4f} {u}",
        f"p90={metrics[f'p90_error_{u}']:.4f} {u}",
        f"<=1{u}={metrics[f'within_1{u}']:.3f}",
        f"<=2{u}={metrics[f'within_2{u}']:.3f}",
        f"<=3{u}={metrics[f'within_3{u}']:.3f}",
    ]
    if task == "classification":
        bits.extend([
            f"acc={metrics['classification_accuracy']:.3f}",
            f"macroF1={metrics['macro_f1']:.3f}",
        ])
    bits.extend([
        f"train={metrics['train_seconds']:.2f}s",
        f"infer={metrics['infer_ms_per_sample']:.3f} ms/sample",
    ])
    print(f"\n[{name}] " + " | ".join(bits), flush=True)


def run_classification_baselines(X_train, X_test, y_test, rp_train, rp_test, rp_coords, unit, args, out_dir: Path):
    models = build_classification_models(args)
    per_model = {}
    summary = []
    model_dir = out_dir / "models"
    ensure_dir(model_dir)
    stages_per_model = 4
    progress = ProgressBar(len(models) * stages_per_model, desc="Classical baselines", enabled=not args.no_progress)
    progress.start()

    for model_idx, (name, model) in enumerate(models.items(), start=1):
        base = (model_idx - 1) * stages_per_model
        progress.update(base, extra=f"starting {name} ({model_idx}/{len(models)})")

        t0 = time.time()
        progress.update(base + 1, extra=f"{name}: fitting on {len(X_train)} samples")
        model.fit(X_train, rp_train)
        train_seconds = time.time() - t0

        t1 = time.time()
        progress.update(base + 2, extra=f"{name}: predicting {len(X_test)} test samples")
        pred_rp = model.predict(X_test)
        infer_seconds = time.time() - t1
        pred_xy = rp_labels_to_xy(pred_rp, rp_coords)

        metrics = localisation_metrics(y_test, pred_xy, unit)
        metrics["classification_accuracy"] = float(accuracy_score(rp_test, pred_rp))
        metrics["train_seconds"] = float(train_seconds)
        metrics["infer_seconds_total"] = float(infer_seconds)
        metrics["infer_ms_per_sample"] = float(1000.0 * infer_seconds / max(len(X_test), 1))

        report = classification_report(rp_test, pred_rp, output_dict=True, zero_division=0)
        metrics["macro_f1"] = float(report["macro avg"]["f1-score"])
        metrics["weighted_f1"] = float(report["weighted avg"]["f1-score"])

        per_model[name] = metrics
        summary.append((name, metrics[f"mean_error_{unit}"]))

        rows = []
        errors = np.linalg.norm(pred_xy - y_test, axis=1)
        for i in range(len(X_test)):
            rows.append({
                "true_x": float(y_test[i, 0]),
                "true_y": float(y_test[i, 1]),
                "pred_x": float(pred_xy[i, 0]),
                "pred_y": float(pred_xy[i, 1]),
                f"error_{unit}": float(errors[i]),
                "true_rp": int(rp_test[i]),
                "pred_rp": int(pred_rp[i]),
            })
        progress.update(base + 3, extra=f"{name}: saving predictions and model")
        save_predictions_csv(out_dir / f"predictions_{name}.csv", rows)
        joblib.dump(model, model_dir / f"{name}_{args.task}.joblib")
        progress.update(base + 4, extra=f"{name}: done | mean={metrics[f'mean_error_{unit}']:.4f}{unit} | acc={metrics['classification_accuracy']:.3f}")
        print_baseline_result(name, metrics, task=args.task)

    progress.close(extra="all baselines done")
    summary.sort(key=lambda x: x[1])
    return per_model, {
        "task": args.task,
        "best_model_by_mean_error": summary[0][0],
        "ranking_by_mean_error": [{"model": k, f"mean_error_{unit}": float(v)} for k, v in summary],
    }


def run_regression_baselines(X_train, X_test, y_train, y_test, unit, args, out_dir: Path):
    models = build_regression_models(args)
    per_model = {}
    summary = []
    model_dir = out_dir / "models"
    ensure_dir(model_dir)
    stages_per_model = 4
    progress = ProgressBar(len(models) * stages_per_model, desc="Classical baselines", enabled=not args.no_progress)
    progress.start()

    for model_idx, (name, model) in enumerate(models.items(), start=1):
        base = (model_idx - 1) * stages_per_model
        progress.update(base, extra=f"starting {name} ({model_idx}/{len(models)})")

        t0 = time.time()
        progress.update(base + 1, extra=f"{name}: fitting on {len(X_train)} samples")
        model.fit(X_train, y_train)
        train_seconds = time.time() - t0

        t1 = time.time()
        progress.update(base + 2, extra=f"{name}: predicting {len(X_test)} test samples")
        pred_xy = np.asarray(model.predict(X_test), dtype=np.float32)
        infer_seconds = time.time() - t1
        pred_xy = np.nan_to_num(pred_xy, nan=0.0, posinf=0.0, neginf=0.0)

        metrics = localisation_metrics(y_test, pred_xy, unit)
        metrics["train_seconds"] = float(train_seconds)
        metrics["infer_seconds_total"] = float(infer_seconds)
        metrics["infer_ms_per_sample"] = float(1000.0 * infer_seconds / max(len(X_test), 1))
        per_model[name] = metrics
        summary.append((name, metrics[f"mean_error_{unit}"]))

        rows = []
        errors = np.linalg.norm(pred_xy - y_test, axis=1)
        for i in range(len(X_test)):
            rows.append({
                "true_x": float(y_test[i, 0]),
                "true_y": float(y_test[i, 1]),
                "pred_x": float(pred_xy[i, 0]),
                "pred_y": float(pred_xy[i, 1]),
                f"error_{unit}": float(errors[i]),
            })
        progress.update(base + 3, extra=f"{name}: saving predictions and model")
        save_predictions_csv(out_dir / f"predictions_{name}.csv", rows)
        joblib.dump(model, model_dir / f"{name}_{args.task}.joblib")
        progress.update(base + 4, extra=f"{name}: done | mean={metrics[f'mean_error_{unit}']:.4f}{unit}")
        print_baseline_result(name, metrics, task=args.task)

    progress.close(extra="all baselines done")
    summary.sort(key=lambda x: x[1])
    return per_model, {
        "task": args.task,
        "best_model_by_mean_error": summary[0][0],
        "ranking_by_mean_error": [{"model": k, f"mean_error_{unit}": float(v)} for k, v in summary],
    }


def cmd_baselines(args):
    _require_sklearn_baselines()
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    d = load_processed(Path(args.processed))
    X_train, X_test, y_train, y_test = d["X_train"], d["X_test"], d["y_train"], d["y_test"]
    rp_train, rp_test, rp_coords, unit = d["rp_train"], d["rp_test"], d["rp_coords"], d["coord_unit"]
    if len(X_test) == 0:
        raise ValueError("The processed dataset contains no test packets.")

    print(f"Loaded processed dataset: train={len(X_train)} test={len(X_test)} features={X_train.shape[1]} RPs={len(rp_coords)} task={args.task}", flush=True)

    meta = {
        "processed": str(Path(args.processed).resolve()),
        "task": args.task,
        "num_train_samples": int(len(X_train)),
        "num_test_samples": int(len(X_test)),
        "num_features": int(X_train.shape[1]),
        "num_reference_points": int(len(rp_coords)),
        "hyperparameters": {
            "knn_k": args.knn_k,
            "knn_weights": args.knn_weights,
            "svm_c": args.svm_c,
            "svm_kernel": args.svm_kernel,
            "svm_gamma": args.svm_gamma,
            "rf_trees": args.rf_trees,
            "rf_max_depth": args.rf_max_depth,
            "rf_min_samples_leaf": args.rf_min_samples_leaf,
        },
    }
    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if args.task == "classification":
        per_model, summary = run_classification_baselines(X_train, X_test, y_test, rp_train, rp_test, rp_coords, unit, args, out_dir)
    else:
        per_model, summary = run_regression_baselines(X_train, X_test, y_train, y_test, unit, args, out_dir)

    with open(out_dir / "metrics_per_model.json", "w", encoding="utf-8") as f:
        json.dump(per_model, f, indent=2)
    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    for model_name, metrics in per_model.items():
        print(f"\n[{model_name}]")
        print(json.dumps(metrics, indent=2))
    print(f"Saved outputs to {out_dir}")


# Command-line argument definitions.
def build_argparser():
    p = argparse.ArgumentParser(description="DeepFi-style CSI localisation pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prepare = sub.add_parser("prepare", help="Load raw Intel 5300 CSI dataset and build a processed dataset")
    p_prepare.add_argument("--raw-root", required=True, help="Folder containing RP subfolders")
    p_prepare.add_argument("--out-dir", required=True, help="Where to save processed_dataset.npz")
    p_prepare.add_argument("--train-ratio", type=float, default=0.8, help="Packet-level train split ratio per RP")
    p_prepare.add_argument("--grid-spacing-m", type=float, default=None, help="Metres between adjacent grid points. Without it, errors are reported in grid units")
    p_prepare.add_argument("--max-packets-per-rp", type=int, default=None, help="Optional cap for faster experiments")
    p_prepare.set_defaults(func=cmd_prepare)

    p_train = sub.add_parser("train", help="Train one DeepFi-style autoencoder per RP")
    p_train.add_argument("--processed", required=True, help="Path to processed_dataset.npz")
    p_train.add_argument("--out-dir", required=True, help="Output folder for trained models")
    p_train.add_argument("--hidden-dims", nargs=4, type=int, default=[500, 300, 150, 50])
    p_train.add_argument("--epochs", type=int, default=40)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--noise-std", type=float, default=0.01)
    p_train.add_argument("--cpu", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate trained models on processed test data")
    p_eval.add_argument("--processed", required=True, help="Path to processed_dataset.npz")
    p_eval.add_argument("--model-dir", required=True, help="Folder produced by train")
    p_eval.add_argument("--out-dir", required=True, help="Folder for metrics and predictions")
    p_eval.add_argument("--window-size", type=int, default=10, help="Packets per location estimate")
    p_eval.add_argument("--lambda-sigma", type=float, default=1.0)
    p_eval.add_argument("--top-k", type=int, default=None, help="Restrict weighted average to top-k RPs")
    p_eval.add_argument("--cpu", action="store_true")
    p_eval.add_argument("--no-progress", action="store_true", help="Disable the evaluate progress bar")
    p_eval.set_defaults(func=cmd_evaluate)

    p_pred = sub.add_parser("predict", help="Predict locations for new CSI packet windows")
    p_pred.add_argument("--input", required=True, help="New CSI file (.csv/.npy/.npz/.mat)")
    p_pred.add_argument("--prepare-meta", required=True, help="prepare_meta.pkl from prepare stage")
    p_pred.add_argument("--model-dir", required=True, help="Folder produced by train")
    p_pred.add_argument("--out", required=True, help="Output CSV path")
    p_pred.add_argument("--window-size", type=int, default=10)
    p_pred.add_argument("--lambda-sigma", type=float, default=1.0)
    p_pred.add_argument("--top-k", type=int, default=None)
    p_pred.add_argument("--cpu", action="store_true")
    p_pred.set_defaults(func=cmd_predict)

    p_base = sub.add_parser("baselines", help="Run classical CSI localisation baselines: k-NN, SVM, RF")
    p_base.add_argument("--processed", required=True, help="Path to processed_dataset.npz from prepare stage")
    p_base.add_argument("--out-dir", required=True, help="Output directory for metrics, predictions, and models")
    p_base.add_argument("--task", choices=["classification", "regression"], default="classification")
    p_base.add_argument("--jobs", type=int, default=-1, help="CPU jobs for RF and MultiOutputRegressor")
    p_base.add_argument("--knn-k", type=int, default=5)
    p_base.add_argument("--knn-weights", choices=["uniform", "distance"], default="distance")
    p_base.add_argument("--svm-c", type=float, default=10.0)
    p_base.add_argument("--svm-kernel", choices=["rbf", "linear", "poly", "sigmoid"], default="rbf")
    p_base.add_argument("--svm-gamma", default="scale")
    p_base.add_argument("--rf-trees", type=int, default=300)
    p_base.add_argument("--rf-max-depth", type=int, default=None)
    p_base.add_argument("--rf-min-samples-leaf", type=int, default=1)
    p_base.add_argument("--no-progress", action="store_true", help="Disable the baselines progress bar")
    p_base.set_defaults(func=cmd_baselines)
    return p


# Command-line entry point.
def main():
    parser = build_argparser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

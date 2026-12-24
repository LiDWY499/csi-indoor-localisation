from __future__ import annotations

# Training and evaluation steps shared by the CNN, TCN and Transformer scripts.
import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from csi_common import (
    ProgressBar, build_windows, classification_metrics, ensure_dir, load_processed, localisation_metrics,
    posteriors_to_xy, prediction_rows, save_json, save_predictions_csv, split_train_val,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Makes GPU convolutions repeatable. Other GPU operations can still differ slightly from run to run.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(cpu: bool = False) -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")


# PyTorch dataset wrapper for CSI windows.
class WindowDataset(Dataset):
    def __init__(self, Xw: np.ndarray, yw: np.ndarray):
        self.Xw = torch.tensor(Xw, dtype=torch.float32)
        self.yw = torch.tensor(yw, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.yw)

    def __getitem__(self, idx):
        return self.Xw[idx], self.yw[idx]

    # Fetches a whole batch at once; much faster than collating single windows.
    def __getitems__(self, indices):
        idx = torch.as_tensor(indices)
        return self.Xw[idx], self.yw[idx]


def make_loader(Xw: np.ndarray, yw: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(WindowDataset(Xw, yw), batch_size=batch_size, shuffle=shuffle, collate_fn=lambda batch: batch)


@dataclass
class TrainWindows:
    Xtr: np.ndarray
    ytr: np.ndarray
    Xval: np.ndarray
    yval: np.ndarray
    rp_to_class: Dict[int, int]
    class_to_rp: Dict[int, int]
    rp_coords: Dict[int, np.ndarray]
    coord_unit: str

    @property
    def input_dim(self) -> int:
        return int(self.Xtr.shape[2])

    @property
    def num_classes(self) -> int:
        return len(self.rp_to_class)

    # Metadata every checkpoint needs in order to be evaluated later.
    def checkpoint_meta(self) -> Dict:
        return {
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "rp_to_class": self.rp_to_class,
            "class_to_rp": self.class_to_rp,
            "rp_coords": {int(k): v.tolist() for k, v in self.rp_coords.items()},
            "coord_unit": self.coord_unit,
        }


def load_train_windows(processed: Path, window_size: int, val_ratio: float, seed: int, val_split: str) -> TrainWindows:
    d = load_processed(processed)
    rp_to_class = {int(r): i for i, r in enumerate(np.unique(d["rp_train"]))}
    Xw, rp, _, rec, _ = build_windows(d["X_train"], d["rp_train"], d["y_train"], window_size, d["rec_train"])
    yw = np.asarray([rp_to_class[int(r)] for r in rp], dtype=np.int64)
    tr, va = split_train_val(yw, rec, val_ratio, mode=val_split, seed=seed)
    return TrainWindows(
        Xtr=Xw[tr], ytr=yw[tr], Xval=Xw[va], yval=yw[va],
        rp_to_class=rp_to_class, class_to_rp={i: r for r, i in rp_to_class.items()},
        rp_coords=d["rp_coords"], coord_unit=d["coord_unit"],
    )


# One pass over the data. Trains when an optimizer is given, otherwise only measures.
def run_epoch(model, loader, criterion, device, optimizer=None, grad_clip: float = 0.0):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += loss.item() * len(xb)
            correct += int((logits.argmax(dim=1) == yb).sum())
            seen += len(xb)
    return total_loss / max(seen, 1), correct / max(seen, 1)


@torch.no_grad()
def predict_proba(model, Xw: np.ndarray, device, batch_size: int, desc: str = "", progress: bool = False) -> np.ndarray:
    model.eval()
    starts = range(0, len(Xw), batch_size)
    bar = ProgressBar(len(starts), desc=desc, enabled=progress)
    bar.start()
    out = []
    for step, i in enumerate(starts, start=1):
        xb = torch.from_numpy(Xw[i:i + batch_size]).to(device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
        bar.update(step)
    bar.close(extra="done")
    return np.concatenate(out)


# Evaluate a loaded checkpoint on the test split and optionally save metrics and predictions.
def evaluate_checkpoint(
    model, meta: Dict, processed: Path, out_dir: Optional[Path], aggregation: str, top_k: Optional[int],
    batch_size: int, device, desc: str, progress: bool = True,
) -> Dict:
    d = load_processed(processed)
    if "coord_unit" in meta and meta["coord_unit"] != d["coord_unit"]:
        raise ValueError(
            f"Model was trained with coordinates in '{meta['coord_unit']}' but {processed} uses '{d['coord_unit']}'. "
            "Use the dataset the model was trained on, or retrain."
        )
    window_size = int(meta["window_size"])
    Xw, rp, xy, _, lengths = build_windows(d["X_test"], d["rp_test"], d["y_test"], window_size, d["rec_test"])
    probs = predict_proba(model, Xw, device, batch_size, desc=desc, progress=progress)

    class_to_rp = {int(k): int(v) for k, v in meta["class_to_rp"].items()}
    classes = [class_to_rp[i] for i in range(len(class_to_rp))]
    pred_xy, pred_rp, top_prob = posteriors_to_xy(probs, classes, d["rp_coords"], aggregation, top_k)
    unit = d["coord_unit"]
    metrics = {
        **localisation_metrics(xy, pred_xy, unit),
        **classification_metrics(rp, pred_rp),
        "aggregation": aggregation,
        "top_k": top_k,
        "window_size": window_size,
    }
    if out_dir is not None:
        ensure_dir(out_dir)
        save_json(out_dir / "metrics.json", metrics)
        save_predictions_csv(out_dir / "predictions.csv", prediction_rows(xy, pred_xy, rp, pred_rp, top_prob, lengths, unit))
        print(json.dumps(metrics, indent=2))
        print(f"Saved metrics and predictions to {out_dir}")
    return metrics


# Training loop used by the fixed-configuration CNN, TCN and original Transformer.
def fit_simple(model, data: TrainWindows, args, best_path: Path, model_meta: Dict) -> float:
    device = get_device(args.cpu)
    model.to(device)
    train_loader = make_loader(data.Xtr, data.ytr, args.batch_size, True)
    val_loader = make_loader(data.Xval, data.yval, args.batch_size, False)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_val_acc, best_val_loss, history = -1.0, float("inf"), []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})
        print(f"Epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        # Equal accuracies are split by loss, as in the tuned Transformer script; otherwise the first
        # epoch to reach a perfect validation accuracy would always win.
        if (val_acc, -val_loss) > (best_val_acc, -best_val_loss):
            best_val_acc, best_val_loss = val_acc, val_loss
            meta = {
                **data.checkpoint_meta(), **model_meta, "window_size": args.window_size,
                "seed": args.seed, "val_ratio": args.val_ratio, "val_split": args.val_split,
            }
            torch.save({"state_dict": model.state_dict(), "meta": meta}, best_path)
    save_json(best_path.parent.parent / "train_history.json", history)
    print(f"Saved best model to {best_path}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    return best_val_acc


# ---------------------------------------------------------------- shared command-line options

def add_split_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--val-split", choices=["block", "random"], default="block",
                   help="block: validate on the last part of each recording. random: the original shuffled split")


def add_simple_train_args(p: argparse.ArgumentParser, dropout: float) -> None:
    p.add_argument("--processed", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--window-size", type=int, default=10)
    p.add_argument("--dropout", type=float, default=dropout)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    add_split_args(p)


def add_eval_args(p: argparse.ArgumentParser, batch_size: int = 128) -> None:
    p.add_argument("--processed", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--batch-size", type=int, default=batch_size)
    p.add_argument("--aggregation", choices=["argmax", "weighted"], default="argmax")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-progress", action="store_true")

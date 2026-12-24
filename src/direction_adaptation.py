from __future__ import annotations

# Direction-adaptation experiment on the Figshare cross-direction splits: can a model that estimates
# transmitter distance from one direction (bearing from the receiver) work at another direction?
# The transmitter stands somewhere else in the target data; it is not the same spot with a turned device.
#
# Input: processed_dataset.npz from figshare_intel5300_prepare.py in mode train30-testminus60 or
# trainminus60-test30. The training split is the source direction, the test split the target.
#
# Each target recording is cut in time: the first --adapt-fraction is the adaptation pool and the
# rest is the evaluation part. Every method is scored on the same evaluation part, which no method
# sees during training. Unsupervised methods use the pool without labels; few-shot methods use
# labels from the first windows of the pool only; the oracle uses the whole labelled pool and is an
# upper reference, not an adaptation method.
import argparse
import copy
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from csi_common import (
    build_windows, classification_metrics, ensure_dir, load_processed, localisation_metrics, posteriors_to_xy,
    save_json, split_train_val,
)
from csi_training import get_device, make_loader, predict_proba, run_epoch, set_seed

NEURAL_METHODS = ["source_only", "standardise", "coral", "adabn", "dann", "fewshot", "oracle"]
KNN_METHODS = ["knn_source_only", "knn_standardise", "knn_coral", "knn_oracle"]


# ---------------------------------------------------------------- data

@dataclass
class Packets:
    X: np.ndarray
    rp: np.ndarray
    xy: np.ndarray
    rec: np.ndarray


def _take(d: Dict, prefix: str, idx: Optional[np.ndarray] = None) -> Packets:
    sel = slice(None) if idx is None else idx
    return Packets(d[f"X_{prefix}"][sel], d[f"rp_{prefix}"][sel], d[f"y_{prefix}"][sel], d[f"rec_{prefix}"][sel])


# Cut each target recording in time: the first part is the adaptation pool, the rest is evaluation.
def split_target(rec: np.ndarray, adapt_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    if not 0.0 < adapt_fraction < 1.0:
        raise ValueError("--adapt-fraction must be between 0 and 1")
    pool, held = [], []
    for r in np.unique(rec):
        idx = np.flatnonzero(rec == r)
        cut = min(max(1, int(round(len(idx) * adapt_fraction))), len(idx) - 1)
        pool.append(idx[:cut])
        held.append(idx[cut:])
    return np.concatenate(pool), np.concatenate(held)


# ---------------------------------------------------------------- feature-level alignment
# Each returns transformed (source, pool, evaluation) packets. Target statistics come from the pool only.

def _moments(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu, sd = X.mean(axis=0), X.std(axis=0)
    return mu, np.where(sd < 1e-6, 1.0, sd)


def align_identity(Xs, Xp, Xe):
    return Xs, Xp, Xe


# Standardise each direction with its own statistics (source from source, target from the unlabelled pool).
def align_standardise(Xs, Xp, Xe):
    mu_s, sd_s = _moments(Xs)
    mu_t, sd_t = _moments(Xp)
    return ((Xs - mu_s) / sd_s, (Xp - mu_t) / sd_t, (Xe - mu_t) / sd_t)


def _matrix_power(C: np.ndarray, p: float) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    return (V * np.clip(w, 1e-8, None) ** p) @ V.T


# CORAL (Sun, Feng and Saenko, 2016): after standardising, re-colour the source features so their
# covariance matches the target pool's. The model is then trained on the re-coloured source.
def align_coral(Xs, Xp, Xe, eps: float = 1.0):
    Xs, Xp, Xe = align_standardise(Xs, Xp, Xe)
    I = np.eye(Xs.shape[1])
    Cs = np.cov(Xs, rowvar=False) + eps * I
    Ct = np.cov(Xp, rowvar=False) + eps * I
    A = _matrix_power(Cs, -0.5) @ _matrix_power(Ct, 0.5)
    return (Xs @ A).astype(np.float32), Xp, Xe


ALIGNERS: Dict[str, Callable] = {"identity": align_identity, "standardise": align_standardise, "coral": align_coral}


@dataclass
class Windows:
    X: np.ndarray
    y: np.ndarray        # class index
    xy: np.ndarray
    rec: np.ndarray
    lengths: np.ndarray


def to_windows(p: Packets, X: np.ndarray, rp_to_class: Dict[int, int], window_size: int) -> Windows:
    Xw, rp, xy, rec, lengths = build_windows(X.astype(np.float32), p.rp, p.xy, window_size, p.rec)
    y = np.asarray([rp_to_class[int(r)] for r in rp], dtype=np.int64)
    return Windows(Xw, y, xy, rec, lengths)


def subset(w: Windows, idx: np.ndarray) -> Windows:
    return Windows(w.X[idx], w.y[idx], w.xy[idx], w.rec[idx], w.lengths[idx])


# The first k windows (in time) of each class in the pool: what a short labelled calibration would collect.
def first_k_per_class(w: Windows, k: int) -> np.ndarray:
    return np.concatenate([np.flatnonzero(w.y == c)[:k] for c in np.unique(w.y)])


# ---------------------------------------------------------------- models

def make_model(name: str, input_dim: int, num_classes: int, window_size: int) -> nn.Module:
    if name == "cnn":
        from cnn_csi_windowed import CSICNNClassifier
        return CSICNNClassifier(window_size, num_classes, dropout=0.2, channels=32)
    if name == "tcn":
        from tcn_csi_windowed import CSITCNClassifier
        return CSITCNClassifier(input_dim, num_classes, window_size, proj_dim=64, channels=64, levels=4, kernel_size=3, dropout=0.2)
    if name == "transformer":
        # The final configuration from the report ("Focus C").
        from transformer_csi_tuned import CSITransformerClassifier
        return CSITransformerClassifier(
            input_dim, num_classes, window_size, d_model=128, nhead=4, num_layers=2, dim_feedforward=384,
            dropout=0.2, input_dropout=0.05,
        )
    raise ValueError(f"Unknown model: {name}")


def has_batchnorm(model: nn.Module) -> bool:
    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


# Every model here ends in head[-1], a Linear layer; its input is the representation DANN aligns.
class FeatureTap:
    def __init__(self, model: nn.Module):
        self.features: Optional[torch.Tensor] = None
        self.handle = model.head[-1].register_forward_hook(self._hook)
        self.dim = model.head[-1].in_features

    def _hook(self, _module, inputs, _output):
        self.features = inputs[0]

    def remove(self):
        self.handle.remove()


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


@dataclass
class TrainSettings:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    val_ratio: float
    seed: int
    device: torch.device


def _optimiser(params, s: TrainSettings, epochs: int):
    opt = torch.optim.AdamW(params, lr=s.lr, weight_decay=s.weight_decay)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))


# Train on labelled windows; keep the epoch with the best accuracy on a block-validation split of them.
# Equal accuracies are split by loss: on this dataset accuracy reaches 1.0 in the first epoch.
def train_supervised(model: nn.Module, w: Windows, s: TrainSettings) -> nn.Module:
    tr, va = split_train_val(w.y, w.rec, s.val_ratio, mode="block", seed=s.seed)
    model.to(s.device)
    train_loader = make_loader(w.X[tr], w.y[tr], s.batch_size, True)
    val_loader = make_loader(w.X[va], w.y[va], s.batch_size, False)
    criterion = nn.CrossEntropyLoss()
    opt, sched = _optimiser(model.parameters(), s, s.epochs)
    best, best_state = (-1.0, 0.0), None
    for _ in range(s.epochs):
        run_epoch(model, train_loader, criterion, s.device, optimizer=opt, grad_clip=1.0)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, s.device)
        sched.step()
        if (val_acc, -val_loss) > best:
            best, best_state = (val_acc, -val_loss), copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


# DANN (Ganin et al., 2016): a domain classifier behind a gradient-reversal layer pushes the shared
# representation to be indistinguishable between source and unlabelled target windows.
# Checkpoints are chosen on source validation accuracy, since no target labels may be used.
def train_dann(model: nn.Module, src: Windows, pool: Windows, s: TrainSettings) -> nn.Module:
    tr, va = split_train_val(src.y, src.rec, s.val_ratio, mode="block", seed=s.seed)
    model.to(s.device)
    tap = FeatureTap(model)
    disc = nn.Sequential(nn.Linear(tap.dim, 64), nn.ReLU(), nn.Linear(64, 1)).to(s.device)
    train_loader = make_loader(src.X[tr], src.y[tr], s.batch_size, True)
    val_loader = make_loader(src.X[va], src.y[va], s.batch_size, False)
    target = torch.from_numpy(pool.X)
    gen = torch.Generator().manual_seed(s.seed)
    ce, bce = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
    opt, sched = _optimiser(list(model.parameters()) + list(disc.parameters()), s, s.epochs)
    total = max(s.epochs * len(train_loader), 1)
    best, best_state, step = (-1.0, 0.0), None, 0
    for _ in range(s.epochs):
        model.train(); disc.train()
        for xb, yb in train_loader:
            lam = 2.0 / (1.0 + math.exp(-10.0 * step / total)) - 1.0
            xt = target[torch.randint(len(target), (len(xb),), generator=gen)]
            x = torch.cat([xb, xt]).to(s.device)
            logits = model(x)
            d_logits = disc(GradReverse.apply(tap.features, lam)).squeeze(1)
            d_true = torch.cat([torch.zeros(len(xb)), torch.ones(len(xt))]).to(s.device)
            loss = ce(logits[: len(xb)], yb.to(s.device)) + bce(d_logits, d_true)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        sched.step()
        val_loss, val_acc = run_epoch(model, val_loader, ce, s.device)
        if (val_acc, -val_loss) > best:
            best, best_state = (val_acc, -val_loss), copy.deepcopy(model.state_dict())
    tap.remove()
    model.load_state_dict(best_state)
    return model


# AdaBN (Li et al., 2018): re-estimate BatchNorm statistics on unlabelled target windows. Weights are unchanged.
# The pool is stored one class after another, so it is shuffled first. Batches of a single class would give
# every layer the spread within a class instead of the spread of the target data.
@torch.no_grad()
def adapt_batchnorm(model: nn.Module, pool: Windows, s: TrainSettings) -> nn.Module:
    model = copy.deepcopy(model)
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
            m.momentum = None      # cumulative average over all pool batches
            m.train()
    order = np.random.default_rng(s.seed).permutation(len(pool.X))
    for i in range(0, len(order), s.batch_size):
        rows = np.sort(order[i:i + s.batch_size])
        if len(rows) > 1:      # BatchNorm cannot take statistics from one window
            model(torch.from_numpy(pool.X[rows]).to(s.device))
    model.eval()
    return model


# Fine-tune a source model on a few labelled target windows for a fixed number of epochs.
# BatchNorm statistics stay frozen: a handful of windows cannot estimate them.
def fine_tune(model: nn.Module, shots: Windows, s: TrainSettings, epochs: int, lr: float) -> nn.Module:
    model = copy.deepcopy(model)
    loader = make_loader(shots.X, shots.y, min(s.batch_size, len(shots.y)), True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=s.weight_decay)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        for xb, yb in loader:
            loss = criterion(model(xb.to(s.device)), yb.to(s.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


# ---------------------------------------------------------------- k-NN (packet classifier, window-averaged)

def knn_window_probs(Xs_packets: np.ndarray, ys_packets: np.ndarray, w_eval: Windows, args, seed: int) -> np.ndarray:
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    keep = []
    for c in np.unique(ys_packets):
        idx = np.flatnonzero(ys_packets == c)
        if args.knn_max_train_per_class and len(idx) > args.knn_max_train_per_class:
            idx = idx[np.linspace(0, len(idx) - 1, args.knn_max_train_per_class).astype(int)]
        keep.append(idx)
    keep = np.concatenate(keep)
    clf = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=args.knn_k, weights="distance"))])
    clf.fit(Xs_packets[keep], ys_packets[keep])
    n, ws, f = w_eval.X.shape
    probs = clf.predict_proba(w_eval.X.reshape(-1, f)).reshape(n, ws, -1)
    mask = (np.arange(ws)[None, :] < w_eval.lengths[:, None]).astype(np.float64)
    out = (probs * mask[:, :, None]).sum(axis=1) / w_eval.lengths[:, None]
    full = np.zeros((n, args._num_classes))
    full[:, clf.classes_] = out
    return full


# ---------------------------------------------------------------- scoring

def score(probs: np.ndarray, w: Windows, classes: List[int], rp_coords: Dict, unit: str) -> Dict:
    pred_xy, pred_rp, _ = posteriors_to_xy(probs, classes, rp_coords, "argmax")
    true_rp = np.asarray(classes)[w.y]
    loc = localisation_metrics(w.xy, pred_xy, unit)
    cls = classification_metrics(true_rp, pred_rp)
    return {
        "accuracy": cls["classification_accuracy_windowed"],
        "macro_f1": cls["macro_f1_windowed"],
        "mean_error": loc[f"mean_error_{unit}"],
        "median_error": loc[f"median_error_{unit}"],
        "p90_error": loc[f"p90_error_{unit}"],
    }


# Scores that need no CSI: a guess drawn uniformly from the classes, and always answering the one class
# with the lowest mean error (3 m for distances 1-5 m).
def chance_level(w: Windows, classes: List[int], rp_coords: Dict) -> Dict:
    coords = np.stack([rp_coords[c] for c in classes])
    dists = np.linalg.norm(w.xy[:, None, :] - coords[None, :, :], axis=2)
    return {"accuracy": 1.0 / len(classes), "mean_error": float(dists.mean(axis=1).mean()),
            "constant_mean_error": float(dists.mean(axis=0).min())}


# ---------------------------------------------------------------- experiment

def run(args) -> List[Dict]:
    d = load_processed(Path(args.processed))
    classes = sorted(int(r) for r in np.unique(d["rp_train"]))
    if set(np.unique(d["rp_test"]).tolist()) - set(classes):
        raise ValueError("The test split has classes the training split lacks; use a cross-direction mode.")
    rp_to_class = {r: i for i, r in enumerate(classes)}
    args._num_classes = len(classes)
    unit, rp_coords = d["coord_unit"], d["rp_coords"]

    source = _take(d, "train")
    pool_idx, eval_idx = split_target(d["rec_test"], args.adapt_fraction)
    pool, held = _take(d, "test", pool_idx), _take(d, "test", eval_idx)

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    ws = args.window_size
    eval_windows = to_windows(held, held.X, rp_to_class, ws)
    chance = chance_level(eval_windows, classes, rp_coords)
    save_json(out_dir / "config.json", {
        **{k: v for k, v in vars(args).items() if not k.startswith("_") and k != "func"},
        "coord_unit": unit, "classes": classes, "features": d["features"], "num_features": int(source.X.shape[1]),
        "packets": {"source": len(source.X), "target_pool": len(pool.X), "target_eval": len(held.X)},
        "eval_windows": len(eval_windows.y), "chance": chance,
    })
    print(f"Source packets {len(source.X)} | target pool {len(pool.X)} | target evaluation {len(held.X)} "
          f"({len(eval_windows.y)} windows) | classes {len(classes)} | chance accuracy {chance['accuracy']:.3f}, "
          f"chance mean error {chance['mean_error']:.3f} {unit}, best constant answer {chance['constant_mean_error']:.3f} {unit}")

    device = get_device(args.cpu)
    rows: List[Dict] = []
    aligned_cache: Dict[str, Tuple[Windows, Windows, Windows, Tuple]] = {}

    def aligned(kind: str):
        if kind not in aligned_cache:
            Xs, Xp, Xe = ALIGNERS[kind](source.X, pool.X, held.X)
            aligned_cache[kind] = (
                to_windows(source, Xs, rp_to_class, ws), to_windows(pool, Xp, rp_to_class, ws),
                to_windows(held, Xe, rp_to_class, ws), (Xs, Xp),
            )
        return aligned_cache[kind]

    def record(method: str, seed: int, probs: np.ndarray, w: Windows, **extra):
        row = {"method": method, "seed": seed, **extra, **score(probs, w, classes, rp_coords, unit)}
        rows.append(row)
        print(f"  {method:<22} seed={seed} acc={row['accuracy']:.4f} mean_error={row['mean_error']:.4f} {unit}")
        write_rows(out_dir / "results.csv", rows)

    methods = set(args.methods)
    for seed in args.seeds:
        print(f"\nSeed {seed}")
        set_seed(seed)
        s = TrainSettings(args.epochs, args.batch_size, args.lr, args.weight_decay, args.val_ratio, seed, device)
        predict = lambda m, w: predict_proba(m, w.X, device, args.eval_batch_size)

        src_model = None
        if methods & {"source_only", "adabn", "fewshot"}:
            src_w, pool_w, eval_w, _ = aligned("identity")
            set_seed(seed)
            src_model = train_supervised(make_model(args.model, source.X.shape[1], len(classes), ws), src_w, s)
            if "source_only" in methods:
                record("source_only", seed, predict(src_model, eval_w), eval_w)
            if "adabn" in methods:
                if has_batchnorm(src_model):
                    record("adabn", seed, predict(adapt_batchnorm(src_model, pool_w, s), eval_w), eval_w)
                else:
                    print(f"  adabn skipped: the {args.model} model has no BatchNorm layers")
            if "fewshot" in methods:
                for k in args.shots:
                    shots = subset(pool_w, first_k_per_class(pool_w, k))
                    set_seed(seed)
                    tuned = fine_tune(src_model, shots, s, args.finetune_epochs, args.finetune_lr)
                    record(f"fewshot_k{k}", seed, predict(tuned, eval_w), eval_w, shots_per_class=k)

        for kind in ("standardise", "coral"):
            if kind in methods:
                src_w, _, eval_w, _ = aligned(kind)
                set_seed(seed)
                m = train_supervised(make_model(args.model, source.X.shape[1], len(classes), ws), src_w, s)
                record(kind, seed, predict(m, eval_w), eval_w)

        if "dann" in methods:
            src_w, pool_w, eval_w, _ = aligned("identity")
            set_seed(seed)
            m = train_dann(make_model(args.model, source.X.shape[1], len(classes), ws), src_w, pool_w, s)
            record("dann", seed, predict(m, eval_w), eval_w)

        if "oracle" in methods:
            # Standardised with the pool's own statistics, as a model trained only on that direction would be.
            _, pool_w, eval_w, _ = aligned("standardise")
            set_seed(seed)
            m = train_supervised(make_model(args.model, source.X.shape[1], len(classes), ws), pool_w, s)
            record("oracle", seed, predict(m, eval_w), eval_w)

    # k-NN is deterministic, so it runs once.
    if args.with_knn:
        print("\nk-NN")
        ys = np.asarray([rp_to_class[int(r)] for r in source.rp])
        yp = np.asarray([rp_to_class[int(r)] for r in pool.rp])
        for kind, name in (("identity", "knn_source_only"), ("standardise", "knn_standardise"), ("coral", "knn_coral")):
            _, _, eval_w, (Xs, _) = aligned(kind)
            record(name, 0, knn_window_probs(Xs, ys, eval_w, args, 0), eval_w)
        _, _, eval_w, (_, Xp) = aligned("identity")
        record("knn_oracle", 0, knn_window_probs(Xp, yp, eval_w, args, 0), eval_w)

    summary = summarise(rows)
    write_rows(out_dir / "summary.csv", summary)
    write_markdown(out_dir / "summary.md", summary, chance, unit, args)
    print(f"\nSaved results to {out_dir}")
    return rows


def summarise(rows: List[Dict]) -> List[Dict]:
    out = []
    for method in dict.fromkeys(r["method"] for r in rows):
        sel = [r for r in rows if r["method"] == method]
        row = {"method": method, "runs": len(sel)}
        for k in ("accuracy", "macro_f1", "mean_error", "median_error", "p90_error"):
            v = np.array([r[k] for r in sel])
            row[f"{k}_mean"] = float(v.mean())
            row[f"{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out.append(row)
    return out


def write_rows(path: Path, rows: List[Dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_markdown(path: Path, summary: List[Dict], chance: Dict, unit: str, args) -> None:
    lines = [
        f"Model: {args.model} | window {args.window_size} | adaptation pool: first {args.adapt_fraction:.0%} of each target recording | "
        f"seeds: {', '.join(map(str, args.seeds))}",
        "",
        f"| Method | Runs | Accuracy | Mean error ({unit}) |",
        "| --- | --- | --- | --- |",
    ]
    for r in summary:
        lines.append(
            f"| {r['method']} | {r['runs']} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | "
            f"{r['mean_error_mean']:.3f} ± {r['mean_error_std']:.3f} |"
        )
    lines.append(f"| chance (uniform guess) | – | {chance['accuracy']:.3f} | {chance['mean_error']:.3f} |")
    lines.append(f"| best constant answer | – | – | {chance['constant_mean_error']:.3f} |")
    lines += ["", "± is the standard deviation across seeds. k-NN rows are deterministic and run once."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Direction-adaptation experiment on a Figshare cross-direction split")
    p.add_argument("--processed", required=True, help="processed_dataset.npz from a train30-testminus60 or trainminus60-test30 prepare")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", choices=["cnn", "tcn", "transformer"], default="tcn")
    p.add_argument("--methods", nargs="+", choices=NEURAL_METHODS, default=NEURAL_METHODS)
    p.add_argument("--with-knn", action="store_true", help="Also run k-NN with source-only, standardise, CORAL and oracle")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--adapt-fraction", type=float, default=0.5, help="Share of each target recording, from its start, used for adaptation")
    p.add_argument("--shots", nargs="+", type=int, default=[1, 10, 50], help="Labelled target windows per class for few-shot fine-tuning")
    p.add_argument("--window-size", type=int, default=10)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--finetune-epochs", type=int, default=30)
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--knn-k", type=int, default=5)
    p.add_argument("--knn-max-train-per-class", type=int, default=5000)
    p.add_argument("--cpu", action="store_true")
    return p


def main() -> None:
    run(build_argparser().parse_args())


if __name__ == "__main__":
    main()

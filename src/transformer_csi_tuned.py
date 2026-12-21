from __future__ import annotations

# Tuned windowed Transformer model and hyperparameter search.
import argparse
import csv
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from csi_common import ensure_dir, localisation_metrics, posteriors_to_xy, save_json
from csi_training import (
    TrainWindows, add_eval_args, add_split_args, evaluate_checkpoint, get_device, load_train_windows,
    make_loader, predict_proba, run_epoch, set_seed,
)


# Transformer encoder classifier over CSI windows.
class CSITransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        window_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        norm_first: bool = False,
        pooling: str = "cls",
        input_dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        if pooling not in {"cls", "mean"}:
            raise ValueError("pooling must be 'cls' or 'mean'")
        self.window_size = window_size
        self.pooling = pooling
        self.input_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(input_dropout),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, window_size + 1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        b, t, f = x.shape
        if t != self.window_size:
            if t < self.window_size:
                pad = torch.zeros((b, self.window_size - t, f), dtype=x.dtype, device=x.device)
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, : self.window_size, :]
        tok = self.input_proj(x)
        cls = self.cls_token.expand(b, -1, -1)
        tok = torch.cat([cls, tok], dim=1)
        tok = tok + self.pos_embed[:, : tok.shape[1], :]
        enc = self.encoder(tok)
        if self.pooling == "cls":
            pooled = enc[:, 0]
        else:
            pooled = enc[:, 1:].mean(dim=1)
        pooled = self.norm(pooled)
        return self.head(pooled)


@dataclass
class TrainConfig:
    window_size: int = 10
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dim_feedforward: int = 256
    dropout: float = 0.1
    input_dropout: float = 0.0
    norm_first: bool = False
    pooling: str = "cls"
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    grad_clip: float = 1.0
    val_ratio: float = 0.1
    val_split: str = "block"
    patience: int = 12
    min_delta: float = 1e-5
    seed: int = 42
    cpu: bool = False


MODEL_KEYS = (
    "input_dim", "num_classes", "window_size", "d_model", "nhead", "num_layers", "dim_feedforward",
    "dropout", "norm_first", "pooling", "input_dropout",
)


def build_model(settings: Dict) -> CSITransformerClassifier:
    return CSITransformerClassifier(**{k: settings[k] for k in MODEL_KEYS if k in settings})


def load_data(processed: Path, cfg: TrainConfig) -> TrainWindows:
    return load_train_windows(processed, cfg.window_size, cfg.val_ratio, cfg.seed, cfg.val_split)


def train_once(data: TrainWindows, out_dir: Path, cfg: TrainConfig) -> Dict:
    set_seed(cfg.seed)
    ensure_dir(out_dir / "models")
    device = get_device(cfg.cpu)
    print(f"Using device: {device}")
    print(f"Windows: train={len(data.Xtr)} val={len(data.Xval)} ({cfg.val_split} split) | RPs={data.num_classes} | window={cfg.window_size}")

    train_loader = make_loader(data.Xtr, data.ytr, cfg.batch_size, True)
    val_loader = make_loader(data.Xval, data.yval, cfg.batch_size, False)
    settings = {**data.checkpoint_meta(), **asdict(cfg)}
    model = build_model(settings).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))

    best_val_acc, best_val_loss = -1.0, float("inf")
    best_path = out_dir / "models" / "best_transformer.pt"
    history: List[Dict] = []
    stale = 0
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer, grad_clip=cfg.grad_clip)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        row = {
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc,
            "lr": float(optimizer.param_groups[0]["lr"]), "seconds": time.time() - t0,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{cfg.epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={row['lr']:.2e} | {row['seconds']:.1f}s"
        )
        improved = (val_acc > best_val_acc + cfg.min_delta) or (abs(val_acc - best_val_acc) <= cfg.min_delta and val_loss < best_val_loss)
        if improved:
            best_val_acc, best_val_loss, stale = val_acc, val_loss, 0
            meta = {**settings, "best_val_acc": val_acc, "best_val_loss": val_loss}
            torch.save({"state_dict": model.state_dict(), "meta": meta, "config": asdict(cfg)}, best_path)
        else:
            stale += 1
            if cfg.patience > 0 and stale >= cfg.patience:
                print(f"Early stopping at epoch {epoch}: no validation improvement for {cfg.patience} epochs.")
                break

    save_json(out_dir / "train_history.json", history)
    save_json(out_dir / "train_config.json", asdict(cfg))
    print(f"Saved best model to {best_path}")
    print(f"Best validation accuracy: {best_val_acc:.4f} | best validation loss: {best_val_loss:.6f}")
    return {"best_model": str(best_path), "best_val_acc": best_val_acc, "best_val_loss": best_val_loss, "history": history}


def load_model(model_path: Path, device: torch.device):
    ckpt = torch.load(model_path, map_location=device)
    model = build_model(ckpt["meta"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["meta"]


def evaluate_model(processed: Path, model_path: Path, out_dir: Optional[Path], aggregation: str, top_k: Optional[int], batch_size: int, cpu: bool, no_progress: bool) -> Dict:
    device = get_device(cpu)
    model, meta = load_model(model_path, device)
    return evaluate_checkpoint(
        model, meta, processed, out_dir, aggregation, top_k, batch_size, device,
        desc="Evaluating transformer", progress=not no_progress,
    )


# Score a checkpoint on validation windows. The NLL has no label smoothing, so it is
# comparable between configurations that were trained with different smoothing.
def validation_metrics(model_path: Path, data: TrainWindows, batch_size: int, cpu: bool) -> Dict:
    device = get_device(cpu)
    model, _ = load_model(model_path, device)
    probs = predict_proba(model, data.Xval, device, batch_size)
    classes = [data.class_to_rp[i] for i in range(data.num_classes)]
    pred_xy, pred_rp, _ = posteriors_to_xy(probs, classes, data.rp_coords)
    true_rp = np.asarray(classes)[data.yval]
    true_xy = np.stack([data.rp_coords[int(r)] for r in true_rp])
    p_true = np.clip(probs[np.arange(len(probs)), data.yval], 1e-12, 1.0)
    return {
        "val_mean_error": localisation_metrics(true_xy, pred_xy, data.coord_unit)[f"mean_error_{data.coord_unit}"],
        "val_accuracy": float((pred_rp == true_rp).mean()),
        "val_nll": float(-np.log(p_true).mean()),
        "coord_unit": data.coord_unit,
    }


def get_tune_configs(preset: str, base: TrainConfig) -> List[TrainConfig]:

    configs: List[TrainConfig] = []
    if preset == "quick":
        grid = [
            dict(d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.20, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=96, nhead=4, num_layers=2, dim_feedforward=192, dropout=0.15, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=128, nhead=4, num_layers=2, dim_feedforward=256, dropout=0.20, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=128, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.10, input_dropout=0.00, lr=1e-3, weight_decay=1e-4, label_smoothing=0.00, pooling="cls"),
        ]
    elif preset == "overnight":
        grid = [
            dict(d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.10, input_dropout=0.00, lr=1e-3, weight_decay=1e-4, label_smoothing=0.00, pooling="cls"),
            dict(d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.20, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=96, nhead=4, num_layers=2, dim_feedforward=192, dropout=0.15, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=96, nhead=4, num_layers=3, dim_feedforward=192, dropout=0.20, input_dropout=0.05, lr=3e-4, weight_decay=3e-4, label_smoothing=0.05, pooling="cls"),
            dict(d_model=128, nhead=4, num_layers=2, dim_feedforward=256, dropout=0.20, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=128, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.20, input_dropout=0.05, lr=3e-4, weight_decay=3e-4, label_smoothing=0.05, pooling="cls"),
            dict(d_model=128, nhead=8, num_layers=3, dim_feedforward=384, dropout=0.15, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=192, nhead=8, num_layers=3, dim_feedforward=384, dropout=0.10, input_dropout=0.00, lr=5e-4, weight_decay=1e-4, label_smoothing=0.00, pooling="cls"),
            dict(d_model=128, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.20, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="mean"),
        ]
    else:
        grid = [
            dict(d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.20, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=96, nhead=4, num_layers=2, dim_feedforward=192, dropout=0.15, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=128, nhead=4, num_layers=2, dim_feedforward=256, dropout=0.20, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=128, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.20, input_dropout=0.05, lr=3e-4, weight_decay=3e-4, label_smoothing=0.05, pooling="cls"),
            dict(d_model=128, nhead=8, num_layers=3, dim_feedforward=384, dropout=0.15, input_dropout=0.05, lr=5e-4, weight_decay=1e-4, label_smoothing=0.02, pooling="cls"),
            dict(d_model=192, nhead=8, num_layers=3, dim_feedforward=384, dropout=0.10, input_dropout=0.00, lr=5e-4, weight_decay=1e-4, label_smoothing=0.00, pooling="cls"),
        ]

    return [replace(base, **g) for g in grid]


# Rank tuning runs by validation results only. The test set must not influence this choice.
def rank_tuning_results(results: List[Dict]) -> List[Dict]:
    return sorted(results, key=lambda r: (r["val_mean_error"], r["val_nll"]))


# CLI: train the selected model.
def cmd_train(args) -> None:
    cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    train_once(load_data(Path(args.processed), cfg), Path(args.out_dir), cfg)


# CLI: evaluate a trained model and save metrics.
def cmd_evaluate(args) -> None:
    evaluate_model(
        processed=Path(args.processed), model_path=Path(args.model), out_dir=Path(args.out_dir),
        aggregation=args.aggregation, top_k=args.top_k, batch_size=args.batch_size,
        cpu=args.cpu, no_progress=args.no_progress,
    )


# CLI: run Transformer tuning configurations, then test only the winner.
def cmd_tune(args) -> None:
    base = TrainConfig(
        window_size=args.window_size, epochs=args.epochs, batch_size=args.batch_size, val_ratio=args.val_ratio,
        val_split=args.val_split, patience=args.patience, seed=args.seed, cpu=args.cpu,
    )
    configs = get_tune_configs(args.preset, base)
    if args.max_runs is not None:
        configs = configs[: args.max_runs]

    processed, root = Path(args.processed), Path(args.out_dir)
    ensure_dir(root)
    data = load_data(processed, base)
    results: List[Dict] = []
    print(f"Running {len(configs)} Transformer tuning runs | preset={args.preset} | processed={processed}")
    for i, cfg in enumerate(configs, start=1):
        run_name = (
            f"run_{i:02d}_w{cfg.window_size}_d{cfg.d_model}_h{cfg.nhead}_l{cfg.num_layers}_"
            f"ff{cfg.dim_feedforward}_do{cfg.dropout}_lr{cfg.lr}_wd{cfg.weight_decay}_ls{cfg.label_smoothing}_{cfg.pooling}"
        ).replace(".", "p")
        print("\n" + "=" * 88)
        print(f"TUNE RUN {i}/{len(configs)}: {run_name}")
        t0 = time.time()
        info = train_once(data, root / run_name, cfg)
        results.append({
            "run": i, "run_name": run_name, "model_path": info["best_model"], "seconds_total": time.time() - t0,
            **validation_metrics(Path(info["best_model"]), data, args.eval_batch_size, cfg.cpu),
            **asdict(cfg),
        })
        write_tune_csv(root / "tune_results.csv", results)
        print(f"Current best by validation error: {rank_tuning_results(results)[0]['run_name']}")

    ranked = rank_tuning_results(results)
    save_json(root / "tune_results_ranked.json", ranked)
    write_tune_csv(root / "tune_results_ranked.csv", ranked)
    print("\nFinal ranking by validation error:")
    for r in ranked[:10]:
        print(f"#{r['run']:02d} {r['run_name']} | val_error={r['val_mean_error']:.4f} {r['coord_unit']} | val_acc={r['val_accuracy']:.4f} | val_nll={r['val_nll']:.4f}")

    print("\nTest result for the selected configuration:")
    evaluate_model(processed, Path(ranked[0]["model_path"]), root / "best_run_test", "argmax", None, args.eval_batch_size, args.cpu, args.no_progress)
    print(f"Saved tuning table to {root / 'tune_results_ranked.csv'}")


def write_tune_csv(path: Path, rows: List[Dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--processed", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--input-dropout", type=float, default=0.0)
    parser.add_argument("--norm-first", action="store_true", help="Use pre-norm transformer blocks. May show a PyTorch nested tensor warning; harmless.")
    parser.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    add_split_args(parser)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")


# Command-line argument definitions.
def build_argparser():
    p = argparse.ArgumentParser(description="Tuned windowed CSI Transformer for indoor localisation")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train one tuned Transformer configuration")
    add_train_args(p_train)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a trained Transformer")
    add_eval_args(p_eval, batch_size=256)
    p_eval.set_defaults(func=cmd_evaluate)

    p_tune = sub.add_parser("tune", help="Run a Transformer hyperparameter search")
    p_tune.add_argument("--processed", required=True)
    p_tune.add_argument("--out-dir", required=True)
    p_tune.add_argument("--window-size", type=int, default=10)
    p_tune.add_argument("--preset", choices=["quick", "balanced", "overnight"], default="balanced")
    p_tune.add_argument("--epochs", type=int, default=40)
    p_tune.add_argument("--batch-size", type=int, default=64)
    p_tune.add_argument("--eval-batch-size", type=int, default=256)
    add_split_args(p_tune)
    p_tune.add_argument("--patience", type=int, default=10)
    p_tune.add_argument("--max-runs", type=int, default=None)
    p_tune.add_argument("--seed", type=int, default=42)
    p_tune.add_argument("--cpu", action="store_true")
    p_tune.add_argument("--no-progress", action="store_true")
    p_tune.set_defaults(func=cmd_tune)
    return p


# Command-line entry point.
def main() -> None:
    args = build_argparser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

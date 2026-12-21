from __future__ import annotations

# Windowed CNN model for CSI reference-point localisation.
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from csi_common import ensure_dir
from csi_training import (
    add_eval_args, add_simple_train_args, evaluate_checkpoint, fit_simple, get_device, load_train_windows, set_seed,
)


# CNN classifier over packet windows and CSI features.
class CSICNNClassifier(nn.Module):
    def __init__(self, window_size: int, num_classes: int, dropout: float = 0.2, channels: int = 32):
        super().__init__()
        c1 = channels
        c2 = channels * 2
        c3 = channels * 4
        self.window_size = window_size
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=(3, 5), padding=(1, 2)),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2)),
            nn.Conv2d(c1, c2, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Conv2d(c2, c3, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3, c3),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(c3, num_classes),
        )

    def forward(self, x):

        b, t, f = x.shape
        x = x[:, : self.window_size, :]
        if t < self.window_size:
            pad = torch.zeros((b, self.window_size - t, f), dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad], dim=1)
        x = x.unsqueeze(1)
        return self.head(self.features(x))


MODEL_KEYS = ("window_size", "num_classes", "dropout", "channels")


def build_model(meta) -> CSICNNClassifier:
    return CSICNNClassifier(**{k: meta[k] for k in MODEL_KEYS})


def load_model(model_path: Path, device: torch.device):
    ckpt = torch.load(model_path, map_location=device)
    model = build_model(ckpt["meta"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["meta"]


# CLI: train the model.
def cmd_train(args):
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir / "models")
    data = load_train_windows(Path(args.processed), args.window_size, args.val_ratio, args.seed, args.val_split)
    settings = {k: getattr(args, k) for k in MODEL_KEYS if hasattr(args, k)}
    model = build_model({**data.checkpoint_meta(), **settings})
    fit_simple(model, data, args, out_dir / "models" / "best_cnn.pt", settings)


# CLI: evaluate a trained model and save metrics.
def cmd_evaluate(args):
    device = get_device(args.cpu)
    model, meta = load_model(Path(args.model), device)
    evaluate_checkpoint(
        model, meta, Path(args.processed), Path(args.out_dir), args.aggregation, args.top_k,
        args.batch_size, device, desc="Evaluating CNN", progress=not args.no_progress,
    )


# Command-line argument definitions.
def build_argparser():
    p = argparse.ArgumentParser(description="Windowed CSI CNN for indoor localisation")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train on processed_dataset.npz")
    add_simple_train_args(p_train, dropout=0.2)
    p_train.add_argument("--channels", type=int, default=32)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a trained model on processed_dataset.npz")
    add_eval_args(p_eval)
    p_eval.set_defaults(func=cmd_evaluate)
    return p


# Command-line entry point.
def main():
    args = build_argparser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

from __future__ import annotations

# Windowed TCN model for CSI reference-point localisation.
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from csi_common import ensure_dir
from csi_training import (
    add_eval_args, add_simple_train_args, evaluate_checkpoint, fit_simple, get_device, load_train_windows, set_seed,
)


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x if self.chomp_size == 0 else x[:, :, :-self.chomp_size]


class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.net(x)
        res = self.downsample(x)
        return self.relu(out + res)


# TCN classifier over temporal CSI windows.
class CSITCNClassifier(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, window_size: int, proj_dim: int = 64, channels: int = 64, levels: int = 4, kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        self.window_size = window_size
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.ReLU(inplace=True),
        )
        blocks = []
        in_ch = proj_dim
        for i in range(levels):
            dilation = 2 ** i
            blocks.append(TemporalBlock(in_ch, channels, kernel_size, dilation, dropout))
            in_ch = channels
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channels, num_classes),
        )

    def forward(self, x):

        b, t, f = x.shape
        x = x[:, : self.window_size, :]
        if t < self.window_size:
            pad = torch.zeros((b, self.window_size - t, f), dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad], dim=1)
        x = self.input_proj(x)
        x = x.transpose(1, 2)
        x = self.tcn(x)
        return self.head(x)


MODEL_KEYS = (
    "input_dim", "num_classes", "window_size", "proj_dim", "channels", "levels", "kernel_size", "dropout",
)


def build_model(meta) -> CSITCNClassifier:
    return CSITCNClassifier(**{k: meta[k] for k in MODEL_KEYS})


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
    fit_simple(model, data, args, out_dir / "models" / "best_tcn.pt", settings)


# CLI: evaluate a trained model and save metrics.
def cmd_evaluate(args):
    device = get_device(args.cpu)
    model, meta = load_model(Path(args.model), device)
    evaluate_checkpoint(
        model, meta, Path(args.processed), Path(args.out_dir), args.aggregation, args.top_k,
        args.batch_size, device, desc="Evaluating TCN", progress=not args.no_progress,
    )


# Command-line argument definitions.
def build_argparser():
    p = argparse.ArgumentParser(description="Windowed CSI TCN for indoor localisation")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train on processed_dataset.npz")
    add_simple_train_args(p_train, dropout=0.2)
    p_train.add_argument("--proj-dim", type=int, default=64)
    p_train.add_argument("--channels", type=int, default=64)
    p_train.add_argument("--levels", type=int, default=4)
    p_train.add_argument("--kernel-size", type=int, default=3)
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

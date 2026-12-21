from __future__ import annotations

# Basic windowed Transformer model for CSI localisation.
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from csi_common import ensure_dir
from csi_training import (
    add_eval_args, add_simple_train_args, evaluate_checkpoint, fit_simple, get_device, load_train_windows, set_seed,
)


# Transformer encoder classifier over CSI windows.
class CSITransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 90,
        num_classes: int = 1,
        window_size: int = 10,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window_size = window_size
        self.input_proj = nn.Linear(input_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, window_size + 1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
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

    def _reset_parameters(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):

        b, t, _ = x.shape
        if t != self.window_size:
            if t < self.window_size:
                pad = torch.zeros((b, self.window_size - t, x.shape[2]), dtype=x.dtype, device=x.device)
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, : self.window_size, :]
        x = self.input_proj(x)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed[:, : x.shape[1], :]
        x = self.encoder(x)
        x = self.norm(x[:, 0])
        return self.head(x)


MODEL_KEYS = (
    "input_dim", "num_classes", "window_size", "d_model", "nhead", "num_layers", "dim_feedforward", "dropout",
)


def build_model(meta) -> CSITransformerClassifier:
    return CSITransformerClassifier(**{k: meta[k] for k in MODEL_KEYS})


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
    fit_simple(model, data, args, out_dir / "models" / "best_transformer.pt", settings)


# CLI: evaluate a trained model and save metrics.
def cmd_evaluate(args):
    device = get_device(args.cpu)
    model, meta = load_model(Path(args.model), device)
    evaluate_checkpoint(
        model, meta, Path(args.processed), Path(args.out_dir), args.aggregation, args.top_k,
        args.batch_size, device, desc="Evaluating Transformer", progress=not args.no_progress,
    )


# Command-line argument definitions.
def build_argparser():
    p = argparse.ArgumentParser(description="Windowed CSI Transformer for indoor localisation")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train on processed_dataset.npz")
    add_simple_train_args(p_train, dropout=0.1)
    p_train.add_argument("--d-model", type=int, default=128)
    p_train.add_argument("--nhead", type=int, default=4)
    p_train.add_argument("--num-layers", type=int, default=3)
    p_train.add_argument("--dim-feedforward", type=int, default=256)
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

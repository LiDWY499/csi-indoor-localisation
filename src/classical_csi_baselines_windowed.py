


from __future__ import annotations

# Windowed classical CSI baselines: k-NN, SVM and Random Forest.
import argparse
import json
import time
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from csi_common import (
    ProgressBar, classification_metrics, ensure_dir, load_processed, localisation_metrics,
    posteriors_to_xy, prediction_rows, save_json, save_predictions_csv,
)

SEED = 42


def build_models(args) -> Dict[str, object]:
    models = {
        "knn": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=args.knn_k, weights=args.knn_weights)),
        ]),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                C=args.svm_c,
                kernel=args.svm_kernel,
                gamma=args.svm_gamma,
                probability=True,
                random_state=SEED,
            )),
        ]),
        "rf": RandomForestClassifier(
            n_estimators=args.rf_trees,
            max_depth=args.rf_max_depth,
            min_samples_leaf=args.rf_min_samples_leaf,
            n_jobs=args.jobs,
            random_state=SEED,
        ),
    }
    return {name: models[name] for name in args.models}


# Start index and length of each window. Windows never cross classes or recordings.
def window_bounds(rp: np.ndarray, rec: np.ndarray, window_size: int):
    change = np.flatnonzero((np.diff(rp) != 0) | (np.diff(rec) != 0)) + 1
    edges = np.concatenate([[0], change, [len(rp)]])
    starts = np.concatenate([np.arange(a, b, max(window_size, 1)) for a, b in zip(edges[:-1], edges[1:])])
    return starts, np.diff(np.append(starts, len(rp)))


def evaluate_windowed_model(model, d: Dict, args):
    rp_test, unit = d["rp_test"], d["coord_unit"]
    starts, lengths = window_bounds(rp_test, d["rec_test"], args.window_size)
    t0 = time.time()
    # Score packets in large batches, then average within each window.
    chunks = range(0, len(d["X_test"]), args.predict_batch)
    bar = ProgressBar(len(chunks), desc="Scoring packets")
    posteriors = []
    for step, i in enumerate(chunks, start=1):
        posteriors.append(model.predict_proba(d["X_test"][i:i + args.predict_batch]))
        bar.update(step)
    bar.close()
    window_probs = np.add.reduceat(np.concatenate(posteriors), starts, axis=0) / lengths[:, None]
    pred_xy, pred_rp, top_prob = posteriors_to_xy(window_probs, model.classes_, d["rp_coords"], args.aggregation, args.top_k)
    infer_seconds = time.time() - t0

    true_xy, true_rp = d["y_test"][starts], rp_test[starts]
    metrics = {
        **localisation_metrics(true_xy, pred_xy, unit),
        **classification_metrics(true_rp, pred_rp),
        "infer_seconds_total": float(infer_seconds),
        "infer_ms_per_estimate": float(1000.0 * infer_seconds / len(starts)),
    }
    return metrics, prediction_rows(true_xy, pred_xy, true_rp, pred_rp, top_prob, lengths, unit)


# Evenly thin each class in time. Used to keep the SVM tractable on large datasets.
def cap_per_class(rp: np.ndarray, cap) -> np.ndarray:
    if cap is None:
        return np.arange(len(rp))
    keep = []
    for c in np.unique(rp):
        idx = np.flatnonzero(rp == c)
        keep.append(idx if len(idx) <= cap else idx[np.linspace(0, len(idx) - 1, cap).astype(int)])
    return np.sort(np.concatenate(keep))


# Command-line entry point.
def main():
    p = argparse.ArgumentParser(description="DeepFi-like classical CSI baselines with windowed aggregation")
    p.add_argument("--processed", required=True, help="Path to processed_dataset.npz")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument("--window-size", type=int, default=10, help="Packets per estimate")
    p.add_argument("--aggregation", choices=["weighted", "argmax"], default="weighted", help="How to convert RP posterior to final location")
    p.add_argument("--top-k", type=int, default=None, help="Use only top-k RPs for weighted averaging")
    p.add_argument("--models", nargs="+", choices=["knn", "svm", "rf"], default=["knn", "svm", "rf"])
    p.add_argument("--max-train-per-class", type=int, default=None, help="Thin each class to this many training packets (the SVM is very slow on the full Lab data)")
    p.add_argument("--predict-batch", type=int, default=20000, help="Packets scored per batch")
    p.add_argument("--knn-k", type=int, default=5)
    p.add_argument("--knn-weights", choices=["uniform", "distance"], default="distance")
    p.add_argument("--svm-c", type=float, default=10.0)
    p.add_argument("--svm-kernel", choices=["linear", "rbf", "poly", "sigmoid"], default="rbf")
    p.add_argument("--svm-gamma", default="scale")
    p.add_argument("--rf-trees", type=int, default=500)
    p.add_argument("--rf-max-depth", type=int, default=None)
    p.add_argument("--rf-min-samples-leaf", type=int, default=1)
    p.add_argument("--jobs", type=int, default=-1)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "models")

    d = load_processed(Path(args.processed))
    unit = d["coord_unit"]
    keep = cap_per_class(d["rp_train"], args.max_train_per_class)
    X_train, rp_train = d["X_train"][keep], d["rp_train"][keep]
    models = build_models(args)
    per_model = {}
    ranking = []

    print(
        f"Loaded processed dataset: train={len(X_train)} test={len(d['X_test'])} features={X_train.shape[1]} "
        f"RPs={len(d['rp_coords'])} window_size={args.window_size} aggregation={args.aggregation} top_k={args.top_k}"
    )

    train_bar = ProgressBar(len(models), desc="Training models")
    for idx, (name, model) in enumerate(models.items(), start=1):
        print(f"\n[{name}] fitting...")
        t0 = time.time()
        model.fit(X_train, rp_train)
        train_seconds = time.time() - t0
        joblib.dump(model, out_dir / "models" / f"{name}_windowed.joblib")

        print(f"[{name}] evaluating with windowed aggregation...")
        metrics, rows = evaluate_windowed_model(model, d, args)
        metrics["train_seconds"] = float(train_seconds)
        per_model[name] = metrics
        ranking.append((name, metrics[f"mean_error_{unit}"]))

        save_predictions_csv(out_dir / f"predictions_{name}.csv", rows)
        train_bar.update(idx, extra=f"{name} done | mean={metrics[f'mean_error_{unit}']:.3f}{unit} | win_acc={metrics['classification_accuracy_windowed']:.4f}")
        print(json.dumps(metrics, indent=2))

    ranking.sort(key=lambda x: x[1])
    summary = {
        "window_size": int(args.window_size),
        "aggregation": args.aggregation,
        "top_k": args.top_k,
        "max_train_per_class": args.max_train_per_class,
        "best_model_by_mean_error": ranking[0][0],
        "ranking_by_mean_error": [{"model": name, f"mean_error_{unit}": float(score)} for name, score in ranking],
    }

    save_json(out_dir / "metrics_summary.json", summary)
    save_json(out_dir / "metrics_per_model.json", per_model)

    print("\nSummary:")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary to {out_dir / 'metrics_summary.json'}")
    print(f"Saved per-model metrics to {out_dir / 'metrics_per_model.json'}")


if __name__ == "__main__":
    main()

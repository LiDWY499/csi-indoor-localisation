from __future__ import annotations

# Compare every model on one prepared dataset (Qiang Lab or Meeting Room) with the same training split,
# windows and scoring.
#
# - Neural models use block validation and the report's settings, once per seed.
# - The unit of uncertainty is the reference point: windows from one point are near-copies of each
#   other, so confidence intervals resample reference points, not windows.
# - --order-test asks whether packet order matters. "shuffled_test" scores the normal model on windows
#   whose packets are shuffled. "shuffled_both" trains and tests on shuffled windows; if it matches the
#   normal model, order adds nothing the model needs.
# - --no-val-classical also trains the classical models without the validation packets. Those are the last
#   training packets of each recording, closest in time to the test packets, and the neural models never
#   train on them. The extra results are named knn_no_val, svm_no_val and rf_no_val.
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import cnn_csi_windowed as cnn
import tcn_csi_windowed as tcn
import transformer_csi_tuned as transformer
from classical_csi_baselines_windowed import cap_per_class
from csi_common import build_windows, data_fingerprint, ensure_dir, load_processed, posteriors_to_xy, save_json, split_train_val
from csi_training import TrainWindows, fit_simple, get_device, predict_proba, set_seed

CLASSICAL = ["knn", "svm", "rf"]
NEURAL = ["cnn", "tcn", "transformer"]

# Settings from docs/EXPERIMENTS.md. The Transformer is the report's final configuration ("Focus C").
SIMPLE = {
    "cnn": (cnn, "best_cnn.pt", {"dropout": 0.2, "channels": 32}),
    "tcn": (tcn, "best_tcn.pt", {"dropout": 0.2, "proj_dim": 64, "channels": 64, "levels": 4, "kernel_size": 3}),
}
FOCUS_C = dict(
    d_model=128, nhead=4, num_layers=2, dim_feedforward=384, dropout=0.2, input_dropout=0.05,
    label_smoothing=0.02, weight_decay=1e-4, epochs=80, batch_size=128, lr=5e-4, patience=15,
)


# Shuffle the real packets of each window; zero padding stays at the end.
def shuffle_packets(Xw: np.ndarray, lengths: np.ndarray, seed: int) -> np.ndarray:
    keys = np.random.default_rng(seed).random(Xw.shape[:2])
    keys[np.arange(Xw.shape[1])[None, :] >= lengths[:, None]] = 2.0
    return np.take_along_axis(Xw, np.argsort(keys, axis=1, kind="stable")[:, :, None], axis=1)


# ---------------------------------------------------------------- models

def classical_window_probs(name: str, seed: int, d: Dict, X_test: np.ndarray, lengths: np.ndarray, args) -> Tuple[np.ndarray, np.ndarray]:
    from joblib import Parallel, delayed
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    cap = {"knn": None, "svm": args.svm_max_per_class, "rf": args.rf_max_per_class}[name]
    keep = cap_per_class(d["rp_train"], cap or None)
    X_train, rp_train = d["X_train"][keep], d["rp_train"][keep]

    # Score the real packets, then average the scores within each window.
    real = np.arange(X_test.shape[1])[None, :] < lengths[:, None]
    packets = X_test[real]
    chunks = [packets[i:i + args.predict_batch] for i in range(0, len(packets), args.predict_batch)]
    classes = np.unique(rp_train)
    if name == "rf":
        # Every tree node stores one value per reference point, so a whole forest can need tens of GB.
        # Growing it in groups and adding up their votes gives the same kind of forest in less memory.
        probs = np.zeros((len(packets), len(classes)))
        sizes = [len(g) for g in np.array_split(np.arange(args.rf_trees), max(1, -(-args.rf_trees // 10)))]
        for size, state in zip(sizes, np.random.SeedSequence(seed).generate_state(len(sizes))):
            model = RandomForestClassifier(n_estimators=size, n_jobs=args.jobs, random_state=int(state)).fit(X_train, rp_train)
            probs += np.concatenate([model.predict_proba(c) for c in chunks]) * size / args.rf_trees
    elif name == "svm":
        # Each packet votes for one point. SVM probabilities need five extra fits and are very slow with
        # hundreds of points. Prediction uses one core, so batches are spread over threads.
        model = make_pipeline(StandardScaler(), SVC(C=10.0, kernel="rbf", gamma="scale", cache_size=1000))
        model.fit(X_train, rp_train)
        votes = np.concatenate(Parallel(n_jobs=args.jobs, prefer="threads")(delayed(model.predict)(c) for c in chunks))
        probs = (votes[:, None] == classes[None, :]).astype(np.float32)
    else:
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=args.jobs))
        model.fit(X_train, rp_train)
        probs = np.concatenate([model.predict_proba(c) for c in chunks])
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return np.add.reduceat(probs, starts, axis=0) / lengths[:, None], classes


def train_neural(name: str, seed: int, data: TrainWindows, run_dir: Path, args):
    device = get_device(args.cpu)
    if name == "transformer":
        settings = {**FOCUS_C, **({"epochs": args.epochs} if args.epochs else {})}
        cfg = transformer.TrainConfig(window_size=args.window_size, seed=seed, val_ratio=args.val_ratio, cpu=args.cpu, **settings)
        path = Path(transformer.train_once(data, run_dir, cfg)["best_model"])
        return transformer.load_model(path, device)[0]
    module, filename, settings = SIMPLE[name]
    set_seed(seed)
    ensure_dir(run_dir / "models")
    train_args = argparse.Namespace(
        cpu=args.cpu, batch_size=64, lr=1e-3, weight_decay=1e-4, epochs=args.epochs or 30, window_size=args.window_size,
        seed=seed, val_ratio=args.val_ratio, val_split="block",
    )
    model = module.build_model({**data.checkpoint_meta(), **settings, "window_size": args.window_size})
    fit_simple(model, data, train_args, run_dir / "models" / filename, settings)
    return module.load_model(run_dir / "models" / filename, device)[0]


# ---------------------------------------------------------------- statistics

# Per-window values summed by reference point, so that a bootstrap only has to resample the sums.
def by_point(values: np.ndarray, point: np.ndarray, n_points: int) -> np.ndarray:
    return np.bincount(point, weights=values, minlength=n_points)


class PointBootstrap:
    def __init__(self, point: np.ndarray, reps: int, seed: int = 0):
        self.point, self.n = point, int(point.max()) + 1
        self.counts = np.bincount(point, minlength=self.n).astype(float)
        self.draws = np.random.default_rng(seed).multinomial(self.n, np.full(self.n, 1 / self.n), size=reps)

    def interval(self, values: np.ndarray) -> Tuple[float, float, float]:
        sums = by_point(values, self.point, self.n)
        boot = (self.draws @ sums) / (self.draws @ self.counts)
        low, high = np.percentile(boot, [2.5, 97.5])
        return float(values.mean()), float(low), float(high)


def describe_dataset(d: Dict, train: Dict, test_xy: np.ndarray, test_lengths: np.ndarray) -> Tuple[Dict, Dict[int, float]]:
    ids = sorted(d["rp_coords"])
    coords = np.stack([d["rp_coords"][i] for i in ids]).astype(float)
    dist = np.linalg.norm(coords[:, None] - coords[None], axis=2)
    nearest = np.where(np.eye(len(ids), dtype=bool), np.inf, dist).min(axis=1)
    to_all = np.linalg.norm(test_xy[:, None] - coords[None], axis=2)
    per_rp = [len(np.unique(d["rec_train"][d["rp_train"] == i])) for i in ids]
    return {
        "coord_unit": d["coord_unit"], "reference_points": len(ids),
        "recordings_per_point_min": int(min(per_rp)), "recordings_per_point_max": int(max(per_rp)),
        "train_packets": len(d["X_train"]), "test_packets": len(d["X_test"]),
        "train_windows": train["train"], "validation_windows": train["val"], "test_windows": len(test_lengths),
        "nearest_point_distance_median": float(np.median(nearest)), "chance_accuracy": 1 / len(ids),
        "random_guess_mean_error": float(to_all.mean()), "best_constant_mean_error": float(to_all.mean(axis=0).min()),
    }, dict(zip(ids, nearest))


# ---------------------------------------------------------------- experiment

def run(args) -> List[Dict]:
    d = load_processed(Path(args.processed))
    unit, ws, coords = d["coord_unit"], args.window_size, d["rp_coords"]
    classes = np.unique(d["rp_train"])
    out = Path(args.out_dir)
    ensure_dir(out / "predictions")

    # Finished runs are kept, so an interrupted benchmark can continue, but only with the same settings.
    settings = {k: v for k, v in vars(args).items() if k not in {"out_dir", "models", "seeds", "order_test", "jobs", "bootstrap", "reference", "predict_batch", "no_val_classical"}}
    settings["processed"] = str(Path(args.processed).resolve())
    settings["data"] = data_fingerprint(d)
    if (out / "config.json").exists():
        if json.loads((out / "config.json").read_text(encoding="utf-8"))["settings"] != settings:
            raise SystemExit(f"{out} holds results made with other settings or other data. Choose a new --out-dir.")

    Xw, rp, _, rec, lengths = build_windows(d["X_train"], d["rp_train"], d["y_train"], ws, d["rec_train"])
    Xt, rp_t, xy_t, _, len_t = build_windows(d["X_test"], d["rp_test"], d["y_test"], ws, d["rec_test"])
    y = np.searchsorted(classes, rp)
    tr, va = split_train_val(y, rec, args.val_ratio, mode="block")
    info, nearest = describe_dataset(d, {"train": len(tr), "val": len(va)}, xy_t, len_t)
    save_json(out / "config.json", {"settings": settings, "dataset": info})
    print(json.dumps(info, indent=2))

    def train_windows(X: np.ndarray) -> TrainWindows:
        return TrainWindows(
            Xtr=X[tr], ytr=y[tr], Xval=X[va], yval=y[va], rp_to_class={int(c): i for i, c in enumerate(classes)},
            class_to_rp={i: int(c) for i, c in enumerate(classes)}, rp_coords=coords, coord_unit=unit,
        )

    results: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}

    def path_of(name: str, seed: int) -> Path:
        return out / "predictions" / f"{name}_seed{seed}.npz"

    def record(name: str, seed: int, probs: np.ndarray, probs_classes, seconds: float) -> None:
        pred_xy, pred_rp, _ = posteriors_to_xy(probs, probs_classes, coords, "argmax")
        np.savez_compressed(path_of(name, seed), pred_rp=pred_rp, error=np.linalg.norm(pred_xy - xy_t, axis=1), seconds=seconds)
        load(name, seed)
        r = results[name][seed]
        print(f"== {name:<26} seed={seed} acc={r['correct'].mean():.4f} mean_error={r['error'].mean():.4f} {unit} ({seconds:.0f}s)")

    def load(name: str, seed: int) -> bool:
        if not path_of(name, seed).exists():
            return False
        with np.load(path_of(name, seed)) as f:
            results.setdefault(name, {})[seed] = {
                "pred": f["pred_rp"], "correct": (f["pred_rp"] == rp_t).astype(float), "error": f["error"].astype(float),
                "seconds": float(f["seconds"]),
            }
        return True

    # The packets of the neural models' training windows, in time order within each recording.
    def packets_without_validation() -> Dict:
        real = np.arange(ws)[None, :] < lengths[tr][:, None]
        return {"X_train": Xw[tr][real], "rp_train": np.repeat(rp[tr], lengths[tr])}

    for name in args.models:
        # k-NN and the SVM have no randomness, so they run once.
        for seed in (args.seeds[:1] if name in {"knn", "svm"} else args.seeds):
            if name in CLASSICAL:
                if not load(name, seed):
                    t0 = time.time()
                    record(name, seed, *classical_window_probs(name, seed, d, Xt, len_t, args), time.time() - t0)
                if args.no_val_classical and not load(f"{name}_no_val", seed):
                    t0 = time.time()
                    record(f"{name}_no_val", seed, *classical_window_probs(name, seed, packets_without_validation(), Xt, len_t, args), time.time() - t0)
                continue
            shuffled_test = shuffle_packets(Xt, len_t, seed) if args.order_test else None
            score = lambda m, X: predict_proba(m, X, get_device(args.cpu), 1024)
            needed = [name] + ([f"{name}_shuffled_test"] if args.order_test else [])
            if not all([load(n, seed) for n in needed]):
                t0 = time.time()
                m = train_neural(name, seed, train_windows(Xw), out / "runs" / f"{name}_seed{seed}", args)
                record(name, seed, score(m, Xt), classes, time.time() - t0)
                if args.order_test:
                    record(f"{name}_shuffled_test", seed, score(m, shuffled_test), classes, 0.0)
            if args.order_test and not load(f"{name}_shuffled_both", seed):
                t0 = time.time()
                shuffled_train = shuffle_packets(Xw, lengths, 10_000 + seed)
                m = train_neural(name, seed, train_windows(shuffled_train), out / "runs" / f"{name}_shuffled_both_seed{seed}", args)
                record(f"{name}_shuffled_both", seed, score(m, shuffled_test), classes, time.time() - t0)

    # ------------------------------------------------ summary
    ids = np.array(sorted(coords))
    point = np.unique(rp_t, return_inverse=True)[1]
    boot = PointBootstrap(point, args.bootstrap)
    near = np.array([nearest[int(r)] for r in rp_t])
    rows, runs, averaged = [], [], {}
    for name, by_seed in results.items():
        for seed, r in by_seed.items():
            runs.append({"model": name, "seed": seed, "accuracy": r["correct"].mean(), "mean_error": r["error"].mean(),
                         "median_error": np.median(r["error"]), "p90_error": np.percentile(r["error"], 90), "seconds": r["seconds"]})
        correct = np.mean([r["correct"] for r in by_seed.values()], axis=0)
        error = np.mean([r["error"] for r in by_seed.values()], axis=0)
        averaged[name] = {"accuracy": correct, "mean_error": error}
        wrong = np.concatenate([r["error"][r["correct"] == 0] for r in by_seed.values()])
        wrong_near = np.concatenate([(r["error"] <= near + 1e-4)[r["correct"] == 0] for r in by_seed.values()])
        accs = [r["correct"].mean() for r in by_seed.values()]
        errs = [r["error"].mean() for r in by_seed.values()]
        row = {"model": name, "seeds": len(by_seed)}
        for metric, values, seeds in (("accuracy", correct, accs), ("mean_error", error, errs)):
            mean, low, high = boot.interval(values)
            row.update({metric: mean, f"{metric}_low": low, f"{metric}_high": high,
                        f"{metric}_seed_std": float(np.std(seeds, ddof=1)) if len(seeds) > 1 else None})
        row["error_when_wrong"] = float(wrong.mean()) if len(wrong) else None
        row["wrong_to_nearest_point"] = float(wrong_near.mean()) if len(wrong) else None
        rows.append(row)

    pairs = [(m, args.reference) for m in args.models if m != args.reference]
    pairs += [(f"{m}_{k}", m) for m in args.models if m in NEURAL and args.order_test for k in ("shuffled_test", "shuffled_both")]
    pairs += [(f"{m}_no_val", b) for m in args.models if m in CLASSICAL and args.no_val_classical for b in (args.reference, m)]
    comparisons = []
    for a, b in pairs:
        if a in averaged and b in averaged:
            row = {"model": a, "minus": b}
            for metric in ("accuracy", "mean_error"):
                diff, low, high = boot.interval(averaged[a][metric] - averaged[b][metric])
                row.update({metric: diff, f"{metric}_low": low, f"{metric}_high": high})
            comparisons.append(row)

    for filename, table in (("runs.csv", runs), ("summary.csv", rows), ("comparisons.csv", comparisons)):
        if table:
            with open(out / filename, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
    write_markdown(out / "summary.md", info, rows, comparisons, len(ids), args)
    print(f"\nSaved results to {out}")
    return rows


def write_markdown(path: Path, info: Dict, rows: List[Dict], comparisons: List[Dict], n_points: int, args) -> None:
    unit = "m" if info["coord_unit"] == "m" else "grid units"
    ci = lambda r, k, f: f"{r[k]:{f}} [{r[k + '_low']:{f}}, {r[k + '_high']:{f}}]"
    opt = lambda v, f: "–" if v is None else f"{v:{f}}"
    lines = ["| Dataset | |", "| --- | --- |"] + [f"| {k.replace('_', ' ')} | {v:.4g} |" if isinstance(v, float) else f"| {k.replace('_', ' ')} | {v} |" for k, v in info.items()]
    lines += ["", f"| Model | Seeds | Accuracy [95% CI] | Seed SD | Mean error, {unit} [95% CI] | Seed SD | Mean error when wrong | Wrong answers at the nearest point |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['seeds']} | {ci(r, 'accuracy', '.4f')} | {opt(r['accuracy_seed_std'], '.4f')} | {ci(r, 'mean_error', '.4f')} | "
                     f"{opt(r['mean_error_seed_std'], '.4f')} | {opt(r['error_when_wrong'], '.2f')} | {opt(r['wrong_to_nearest_point'], '.0%')} |")
    if comparisons:
        lines += ["", "| Difference | Accuracy [95% CI] | Mean error [95% CI] |", "| --- | --- | --- |"]
        lines += [f"| {r['model']} − {r['minus']} | {ci(r, 'accuracy', '+.4f')} | {ci(r, 'mean_error', '+.4f')} |" for r in comparisons]
    lines += ["", f"Confidence intervals resample the {n_points} reference points and use seed-averaged results. They do not cover a new session, "
              "device or room: training and test packets come from the same recordings. Intervals are not adjusted for the number of comparisons.",
              f"Training packets per reference point: k-NN all, SVM at most {args.svm_max_per_class or 'all'}, Random Forest at most {args.rf_max_per_class or 'all'}."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare all models on one prepared dataset with shared splits, windows and scoring")
    p.add_argument("--processed", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--models", nargs="+", choices=CLASSICAL + NEURAL, default=["knn", "rf", "cnn", "tcn", "transformer", "svm"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--order-test", action="store_true", help="Also test and train the neural models on windows with shuffled packets")
    p.add_argument("--no-val-classical", action="store_true", help="Also train the classical models without the neural models' validation packets")
    p.add_argument("--reference", choices=CLASSICAL + NEURAL, default="transformer", help="Model the others are compared with")
    p.add_argument("--window-size", type=int, default=10)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=None, help="Override the report's epochs, for smoke tests only")
    p.add_argument("--svm-max-per-class", type=int, default=200, help="Training packets per reference point for the SVM; 0 uses all")
    p.add_argument("--rf-max-per-class", type=int, default=200, help="Training packets per reference point for the Random Forest; 0 uses all")
    p.add_argument("--rf-trees", type=int, default=500)
    p.add_argument("--predict-batch", type=int, default=5000)
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())

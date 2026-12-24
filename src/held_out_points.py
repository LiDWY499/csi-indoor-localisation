from __future__ import annotations

# Can the models locate reference points they never saw?
#
# The matched benchmark tests on later packets from recordings the models were trained on, so a model can
# score well by recognising recordings. Here whole reference points are left out of training and the models
# must place them from the remaining points. A model that has learnt how the signal relates to position
# should beat a constant answer; a model that only recognises recordings should not.
#
# - Points are split into folds at random, so most of a held-out point's neighbours stay in training. This is
#   the easy case. Every point is held out once.
# - Within each fold, 10 % of the remaining points choose the epoch (neural models) or k (k-NN). No model
#   trains on them, and nothing is chosen on the held-out points.
# - The chosen epoch can be an early one, before the model has learnt even its training points. The fully
#   trained model (last epoch) is therefore reported too.
# - "class" models are the benchmark's classifiers, answering with the probability-weighted average of the
#   training points. "coord" models predict the coordinates directly.
# - "signal map" checks the data without any model: do nearby points have similar signals?
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import cnn_csi_windowed as cnn
import tcn_csi_windowed as tcn
import transformer_csi_tuned as transformer
from classical_csi_baselines_windowed import cap_per_class
from csi_common import build_windows, data_fingerprint, ensure_dir, load_processed, save_json
from csi_training import get_device, set_seed
from matched_benchmark import FOCUS_C, SIMPLE, PointBootstrap

METHODS = ["knn", "rf"] + [f"{m}_{head}" for m in ("cnn", "tcn", "transformer") for head in ("class", "coord")]
MODULES = {"cnn": cnn, "tcn": tcn, "transformer": transformer}
K_CHOICES = (1, 3, 5, 10, 20)


def errors(pred_xy: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred_xy - xy, axis=1)


# The single answer with the smallest mean error on the given points (Weiszfeld's algorithm).
def best_constant(points: np.ndarray, steps: int = 200) -> np.ndarray:
    c = points.mean(axis=0)
    for _ in range(steps):
        w = 1 / np.maximum(np.linalg.norm(points - c, axis=1), 1e-9)
        c = (w[:, None] * points).sum(axis=0) / w.sum()
    return c


# Test, validation and training point ids for each fold.
def make_folds(ids: np.ndarray, folds: int, val_ratio: float, seed: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    order = np.random.default_rng(seed).permutation(ids)
    out = []
    for f in range(folds):
        test = order[f::folds]
        rest = np.random.default_rng([seed, f]).permutation(np.setdiff1d(order, test))
        n_val = max(1, int(round(len(rest) * val_ratio)))
        out.append((np.sort(test), np.sort(rest[:n_val]), np.sort(rest[n_val:])))
    return out


# ---------------------------------------------------------------- models
# Each returns a function that turns windows (N x packets x features) into coordinates, a note of what was
# chosen, and the same function for the last epoch (neural models only).

# k-NN over points rather than packets: the nearest packets would nearly all come from one recording.
def fit_knn(Xw, xy, rp, Xval, xy_val, seed, args) -> Tuple[Callable, Dict, Optional[Callable]]:
    packets = Xw.reshape(-1, Xw.shape[2])
    mean, std = packets.mean(axis=0), np.maximum(packets.std(axis=0), 1e-6)
    ids = np.unique(rp)
    signature = np.stack([Xw[rp == i].mean(axis=(0, 1)) for i in ids])
    signature = (signature - mean) / std
    where = np.stack([xy[rp == i][0] for i in ids])

    def predict(X, k):
        q = (X.mean(axis=1) - mean) / std
        d2 = np.maximum((q ** 2).sum(1)[:, None] + (signature ** 2).sum(1)[None] - 2 * q @ signature.T, 0)
        near = np.argsort(d2, axis=1)[:, :k]
        w = 1 / np.maximum(np.sqrt(np.take_along_axis(d2, near, axis=1)), 1e-6)
        return (where[near] * w[:, :, None]).sum(axis=1) / w.sum(axis=1, keepdims=True)

    k = min((k for k in K_CHOICES if k <= len(ids)), key=lambda k: errors(predict(Xval, k), xy_val).mean())
    return (lambda X: predict(X, k)), {"k": int(k)}, None


def fit_rf(Xw, xy, rp, Xval, xy_val, seed, args) -> Tuple[Callable, Dict, Optional[Callable]]:
    from sklearn.ensemble import RandomForestRegressor
    ws = Xw.shape[1]
    packets, labels, targets = Xw.reshape(-1, Xw.shape[2]), np.repeat(rp, ws), np.repeat(xy, ws, axis=0)
    keep = cap_per_class(labels, args.rf_max_per_point or None)
    model = RandomForestRegressor(n_estimators=args.rf_trees, max_features=1 / 3, n_jobs=args.jobs, random_state=seed)
    model.fit(packets[keep], targets[keep])

    def predict(X):
        flat = X.reshape(-1, X.shape[2])
        out = np.concatenate([model.predict(flat[i:i + 50_000]) for i in range(0, len(flat), 50_000)])
        return out.reshape(len(X), X.shape[1], 2).mean(axis=1)

    return predict, {}, None


def fit_neural(name: str, Xw, xy, rp, Xval, xy_val, seed, args) -> Tuple[Callable, Dict, Optional[Callable]]:
    arch, head = name.split("_")
    device = get_device(args.cpu)
    set_seed(seed)
    ids, y = np.unique(rp, return_inverse=True)
    where = np.stack([xy[rp == i][0] for i in ids]).astype(np.float32)
    centre, spread = where.mean(axis=0), where.std()

    settings = FOCUS_C if arch == "transformer" else {**SIMPLE[arch][2], "epochs": 30, "batch_size": 64, "lr": 1e-3, "weight_decay": 1e-4}
    epochs, batch = args.epochs or settings["epochs"], settings["batch_size"]
    outputs = len(ids) if head == "class" else 2
    model = MODULES[arch].build_model({**settings, "input_dim": Xw.shape[2], "window_size": Xw.shape[1], "num_classes": outputs}).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    X_t = torch.from_numpy(Xw).to(device)
    if head == "class":
        target, loss_fn = torch.from_numpy(y).to(device), nn.CrossEntropyLoss(label_smoothing=settings.get("label_smoothing", 0.0))
    else:
        target, loss_fn = torch.from_numpy((xy - centre) / spread).float().to(device), nn.SmoothL1Loss()

    @torch.no_grad()
    def predict(X):
        model.eval()
        out = torch.cat([model(torch.from_numpy(X[i:i + 2048]).to(device)) for i in range(0, len(X), 2048)])
        if head == "class":
            return torch.softmax(out, dim=1).cpu().numpy() @ where
        return out.cpu().numpy() * spread + centre

    best_error, best_epoch, best_state, history = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(X_t), device=device)
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            if len(idx) < 2:      # BatchNorm needs more than one window
                continue
            loss = loss_fn(model(X_t[idx]), target[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        val_error = float(errors(predict(Xval), xy_val).mean())
        history.append(round(val_error, 4))
        if val_error < best_error:
            best_error, best_epoch = val_error, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def predict_from(state):
        def run_model(X):
            model.load_state_dict(state)
            return predict(X)
        return run_model

    return predict_from(best_state), {"epoch": best_epoch, "validation_error_by_epoch": history}, predict_from(last_state)


def fit(name: str, *data) -> Tuple[Callable, Dict, Optional[Callable]]:
    return {"knn": fit_knn, "rf": fit_rf}[name](*data) if name in {"knn", "rf"} else fit_neural(name, *data)


# ---------------------------------------------------------------- signal map

# Compare how far apart points are on the map with how different their average signals are. The p-value
# shuffles which signal belongs to which point (Mantel test).
def signal_map(X: np.ndarray, rp: np.ndarray, coords: Dict[int, np.ndarray], permutations: int = 999) -> Dict:
    from scipy.stats import rankdata
    ids = np.unique(rp)
    sig = np.stack([X[rp == i].mean(axis=0) for i in ids]).astype(float)
    sig = (sig - sig.mean(axis=0)) / np.maximum(sig.std(axis=0), 1e-9)
    xy = np.stack([coords[int(i)] for i in ids]).astype(float)
    dist = lambda a: np.sqrt(np.maximum(((a[:, None] - a[None]) ** 2).sum(axis=2), 0))
    D_map, D_sig = dist(xy), dist(sig)
    iu = np.triu_indices(len(ids), 1)

    def ranked(D):
        r = np.zeros_like(D)
        r[iu] = rankdata(D[iu])
        r += r.T
        return r, r[iu].mean(), r[iu].std()

    (Rm, mm, sm), (Rs, ms, ss) = ranked(D_map), ranked(D_sig)
    corr = lambda R: float(((Rm[iu] - mm) * (R[iu] - ms)).mean() / (sm * ss))
    observed = corr(Rs)
    rng = np.random.default_rng(0)
    null = [corr(Rs[np.ix_(p, p)]) for p in (rng.permutation(len(ids)) for _ in range(permutations))]
    edges = [0, 1, 2, 4, 8, np.inf]
    m, s = D_map[iu], D_sig[iu] / D_sig[iu].mean()
    bins = [{"map_distance": f"{a:g} to {b:g}" if np.isfinite(b) else f"over {a:g}", "pairs": int(((m > a) & (m <= b)).sum()),
             "signal_difference": float(s[(m > a) & (m <= b)].mean())} for a, b in zip(edges, edges[1:]) if ((m > a) & (m <= b)).any()]
    return {"spearman": observed, "p_value": (1 + sum(n >= observed for n in null)) / (permutations + 1), "by_map_distance": bins}


# ---------------------------------------------------------------- experiment

def run(args) -> List[Dict]:
    d = load_processed(Path(args.processed))
    unit, coords = d["coord_unit"], d["rp_coords"]
    out = Path(args.out_dir)
    ensure_dir(out / "predictions")
    settings = {k: v for k, v in vars(args).items() if k not in {"out_dir", "methods", "seeds", "jobs", "bootstrap"}}
    settings["processed"] = str(Path(args.processed).resolve())
    settings["data"] = data_fingerprint(d)
    if (out / "config.json").exists():
        if json.loads((out / "config.json").read_text(encoding="utf-8"))["settings"] != settings:
            raise SystemExit(f"{out} holds results made with other settings or other data. Choose a new --out-dir.")

    # Only full windows are used, so no model sees zero padding.
    def windows(split):
        X, rp, xy, _, n = build_windows(d[f"X_{split}"], d[f"rp_{split}"], d[f"y_{split}"], args.window_size, d[f"rec_{split}"])
        full = n == args.window_size
        return X[full], rp[full], xy[full].astype(float)

    (Xw, rp, xy), (Xt, rp_t, xy_t) = windows("train"), windows("test")
    ids = np.intersect1d(rp, rp_t)
    folds = make_folds(ids, args.folds, args.val_ratio, args.fold_seed)
    where = lambda points: np.stack([coords[int(i)] for i in points]).astype(float)

    # Reference answers that ignore the signal.
    reference = {k: np.full(len(rp_t), np.nan) for k in ("constant", "random_point", "nearest_training_point")}
    for test, _, train in folds:
        m = np.isin(rp_t, test)
        D = np.linalg.norm(xy_t[m][:, None] - where(train)[None], axis=2)
        reference["constant"][m] = errors(best_constant(where(train))[None], xy_t[m])
        reference["random_point"][m], reference["nearest_training_point"][m] = D.mean(axis=1), D.min(axis=1)

    signal = signal_map(d["X_train"], d["rp_train"], coords)
    info = {"coord_unit": unit, "reference_points": len(ids), "folds": args.folds,
            "points_per_fold": {"held_out": len(folds[0][0]), "validation": len(folds[0][1]), "training": len(folds[0][2])}}
    save_json(out / "config.json", {"settings": settings, "dataset": info, "signal_map": signal})
    print(json.dumps({**info, "signal_map": signal}, indent=2))

    held, seen, chosen = {}, {}, {}      # held-out errors per window, known-point error per seed, chosen settings
    for name in args.methods:
        for seed in (args.seeds[:1] if name == "knn" else args.seeds):
            versions = {name: "", f"{name}_last_epoch": "last_"} if name not in {"knn", "rf"} else {name: ""}
            err = {v: np.full(len(rp_t), np.nan) for v in versions}
            seen_err, choices = {v: [] for v in versions}, []
            for f, (test, val, train) in enumerate(folds):
                path = out / "predictions" / f"{name}_seed{seed}_fold{f}.npz"
                is_test, is_seen = np.isin(rp_t, test), np.isin(rp_t, train)
                if not path.exists():
                    t0 = time.time()
                    tr, va = np.isin(rp, train), np.isin(rp, val)
                    predict, choice, predict_last = fit(name, Xw[tr], xy[tr], rp[tr], Xw[va], xy[va], seed, args)
                    pred, pred_seen = predict(Xt[is_test]), predict(Xt[is_seen])
                    last = {} if predict_last is None else {
                        "last_pred_xy": predict_last(Xt[is_test]), "last_seen_error": errors(predict_last(Xt[is_seen]), xy_t[is_seen])}
                    np.savez_compressed(path, pred_xy=pred, seen_error=errors(pred_seen, xy_t[is_seen]), choice=json.dumps(choice),
                                        seconds=time.time() - t0, **last)
                with np.load(path) as z:
                    choices.append(json.loads(str(z["choice"])))
                    for v, prefix in versions.items():
                        err[v][is_test] = errors(z[f"{prefix}pred_xy"], xy_t[is_test])
                        seen_err[v].append(float(z[f"{prefix}seen_error"].mean()))
                        print(f"== {v:<28} seed={seed} fold={f} held_out={err[v][is_test].mean():.3f} "
                              f"(constant {reference['constant'][is_test].mean():.3f}) known_points={seen_err[v][-1]:.3f} {unit} ({float(z['seconds']):.0f}s)")
            for v in versions:
                held.setdefault(v, []).append(err[v])
                seen.setdefault(v, []).append(float(np.mean(seen_err[v])))
            chosen[f"{name}_seed{seed}"] = choices

    # Every held-out point counts through its own windows; intervals resample points.
    boot = PointBootstrap(np.unique(rp_t, return_inverse=True)[1], args.bootstrap)
    near = reference["nearest_training_point"]
    rows = []
    for name, values in [(k, [v]) for k, v in reference.items()] + list(held.items()):
        e = np.mean(values, axis=0)
        row = {"method": name, "seeds": len(values) if name in held else None}
        for key, v in (("held_out_error", e), ("minus_constant", e - reference["constant"])):
            row[key], row[f"{key}_low"], row[f"{key}_high"] = boot.interval(v)
        row["as_close_as_nearest_training_point"] = float(np.mean([(v <= near + 1e-4).mean() for v in values]))
        row["known_point_error"] = float(np.mean(seen[name])) if name in seen else None
        rows.append(row)
    save_json(out / "choices.json", chosen)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_markdown(out / "summary.md", info, signal, rows)
    print(f"\nSaved results to {out}")
    return rows


def write_markdown(path: Path, info: Dict, signal: Dict, rows: List[Dict]) -> None:
    unit = "m" if info["coord_unit"] == "m" else "grid units"
    ci = lambda r, k, f: f"{r[k]:{f}} [{r[k + '_low']:{f}}, {r[k + '_high']:{f}}]"
    opt = lambda v, f: "–" if v is None else f"{v:{f}}"
    n = info["points_per_fold"]
    lines = [f"{info['reference_points']} reference points in {info['folds']} folds (fold 1: {n['held_out']} held out, {n['validation']} validation, {n['training']} training). Errors in {unit}.", "",
             "| Method | Seeds | Error at held-out points [95% CI] | Difference from constant answer [95% CI] | As close as the nearest training point | Error at known points |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        diff = "–" if r["method"] == "constant" else ci(r, "minus_constant", "+.3f")
        lines.append(f"| {r['method']} | {opt(r['seeds'], 'd')} | {ci(r, 'held_out_error', '.3f')} | {diff} | {r['as_close_as_nearest_training_point']:.0%} | {opt(r['known_point_error'], '.3f')} |")
    lines += ["", f"Signal map: Spearman correlation between map distance and signal difference {signal['spearman']:.3f} (permutation p = {signal['p_value']:.3f}).", "",
              "| Map distance between two points | Pairs | Signal difference (average pair = 1) |", "| --- | --- | --- |"]
    lines += [f"| {b['map_distance']} | {b['pairs']} | {b['signal_difference']:.3f} |" for b in signal["by_map_distance"]]
    lines += ["", "constant: best single answer for the training points. random_point: a training point picked at random. nearest_training_point: the best possible answer limited to training points.",
              "_last_epoch: the fully trained model instead of the epoch chosen on the validation points.",
              "Intervals resample reference points and are not adjusted for the number of methods. Neighbouring points may also have been recorded one after another, so similar signals can reflect time as well as place."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Test whether models can place reference points left out of training")
    p.add_argument("--processed", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold-seed", type=int, default=0)
    p.add_argument("--val-ratio", type=float, default=0.1, help="Share of the remaining points used to choose the epoch or k")
    p.add_argument("--window-size", type=int, default=10)
    p.add_argument("--epochs", type=int, default=None, help="Override the usual epochs, for smoke tests only")
    p.add_argument("--rf-trees", type=int, default=200)
    p.add_argument("--rf-max-per-point", type=int, default=200, help="Training packets per reference point for the Random Forest; 0 uses all")
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())

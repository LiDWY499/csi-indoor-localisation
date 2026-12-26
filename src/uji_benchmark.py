from __future__ import annotations

# Test the mall positioning models on UJIIndoorLoc: Wi-Fi scans from phones in three university buildings
# (J. Torres-Sospedra et al., IPIN 2014). Its official test part ("validationData.csv") was recorded about
# four months after the training part. It has no motion data, so there is no walking filter.
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from csi_common import ensure_dir, save_json
from mall_data import Trace
from mall_positioning import Scans, build_vocab, fit, mix
from matched_benchmark import PointBootstrap

ORIGIN = -7700.0, 4864740.0      # map metres; the raw values are too large for the models' number format


def read_uji(path: Path):
    with open(path, encoding="utf-8") as f:
        names = f.readline().strip().replace('"', "").split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    col = {n: i for i, n in enumerate(names)}
    sources = [n for n in names if n.startswith("WAP")]
    traces, groups = [], []
    for k, row in enumerate(data):
        rssi = row[:len(sources)]
        heard = np.flatnonzero(rssi != 100)                      # 100 marks "not heard"
        if not len(heard):
            continue
        floor = f"building {int(row[col['BUILDINGID']])} floor {int(row[col['FLOOR']])}"
        where = np.array([[0.0, row[col["LONGITUDE"]] - ORIGIN[0], row[col["LATITUDE"]] - ORIGIN[1]]])
        traces.append(Trace("uji", floor, str(k), str(int(row[col["PHONEID"]])), "", float(row[col["TIMESTAMP"]]), where,
                            [(0.0, [sources[i] for i in heard], rssi[heard].astype(np.float32), np.zeros(len(heard), np.float32))], np.zeros((0, 3))))
        groups.append((int(row[col["USERID"]]), round(row[col["LONGITUDE"]], 1), round(row[col["LATITUDE"]], 1)))
    return traces, groups


def main():
    p = argparse.ArgumentParser(description="Test the positioning models on UJIIndoorLoc")
    p.add_argument("--data-dir", required=True, help="Folder with trainingData.csv and validationData.csv")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--models", nargs="+", default=["knn", "rf", "report", "signal", "hybrid"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--rf-trees", type=int, default=200)
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = Path(args.out_dir)
    ensure_dir(out)
    train_part, groups = read_uji(Path(args.data_dir) / "trainingData.csv")
    test_part, _ = read_uji(Path(args.data_dir) / "validationData.csv")
    traces = train_part + test_part
    floors = sorted({t.floor for t in train_part})
    # Validation holds out whole person-and-place groups: repeated scans of one spot are nearly identical.
    _, group = np.unique(np.array(groups), axis=0, return_inverse=True)
    held = np.isin(group.ravel(), np.random.default_rng(args.seed).permutation(group.max() + 1)[: (group.max() + 1) // 8])
    tr, va = np.flatnonzero(~held).tolist(), np.flatnonzero(held).tolist()
    te = list(range(len(train_part), len(traces)))
    vocab = build_vocab(traces, tr, 3)
    train, val, test = (Scans(traces, ids, vocab, floors) for ids in (tr, va, te))
    print(f"scans {len(train)}/{len(val)}/{len(test)}, {len(vocab)} access points, {len(floors)} building floors")
    if len(test) < len(te):
        print(f"NOTE: {len(te) - len(test)} test scans heard no access point known from training and are not scored")
    # A bootstrap over places, because a place can have several test scans.
    boot = PointBootstrap(np.unique(np.round(test.xy), axis=0, return_inverse=True)[1].ravel(), args.bootstrap)
    done, rows, chosen = {}, [], {}
    for name in args.models:
        t0 = time.time()
        if name == "hybrid":
            both = lambda part, a: mix(done, part, (a, a), np.zeros(1, dtype=bool))
            share = min(np.arange(0, 1.01, 0.1), key=lambda a: np.linalg.norm(both(0, a)[0] - val.xy, axis=1).mean())
            done[name], choice = (both(0, share), both(1, share)), {"knn_share": round(float(share), 1)}
        else:
            predict, choice = fit(name, train, val, len(floors), args.seed, args)
            done[name] = predict(val), predict(test)
        chosen[name] = choice
        e = {part: np.linalg.norm(done[name][i][0] - s.xy, axis=1) for i, (part, s) in enumerate((("validation", val), ("test", test)))}
        right = done[name][1][2].argmax(axis=1) == test.floor
        mean, low, high = boot.interval(e["test"])
        rows.append({"model": name, "validation_mean_m": e["validation"].mean(), "test_mean_m": mean, "test_low": low, "test_high": high,
                     "test_median_m": np.median(e["test"]), "test_p90_m": np.percentile(e["test"], 90), "right_floor": right.mean()})
        print(f"{name:<8} earlier walks {e['validation'].mean():.2f} m | four months later: mean {mean:.2f} [{low:.2f}, {high:.2f}] median {np.median(e['test']):.2f} floor {right.mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
    save_json(out / "choices.json", chosen)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

from __future__ import annotations

# Position a phone in a shopping mall, and test it the way a navigation app would be used.
#
# Models estimate floor and position from Wi-Fi and beacon signals:
#   knn      weighted k-nearest neighbours over past scans
#   rf       Random Forest
#   report   the report's Transformer ("Focus C") over the last five scans, with a coordinate output
#   signal   a Transformer that reads a scan as a set of signals, so it copes with any number of access points
#   hybrid   weighted average of knn and signal positions, with the floor from signal
# Each can then be followed by a particle filter (+walk), which adds steps, heading and the floor plan.
# +walk+magnetic also compares the magnetic field at every step with a map of it made from the training walks.
#
# - Whole walks are held out. "new-walk" holds out a random fifth of the walks. "later-visit" trains on the
#   first visits and tests on walks at least a week later, on floors surveyed before. "new-phone" trains on
#   the phone with the most walks and tests on all other phones; recordings that do not name their phone are
#   left out of it. A mall without such walks skips the split.
# - Errors are measured only at waypoints, where the surveyor marked the true position, and each estimate
#   uses signals received up to that moment (step detection looks at most one second ahead).
# - Every choice (k, epoch, filter settings) is made on validation walks, never on the test walks.
# - Android allows four Wi-Fi scans in two minutes, and iPhones none. Models therefore also train on Bluetooth
#   beacons alone, and the test walks are repeated with one Wi-Fi scan every 30 s, with only the first four
#   scans, and with beacons only. Settings are chosen for normal and limited phones together.
# - The later visit has a control: a fifth of the walks from the first visits, held out on the same floors.
import argparse
import copy
import csv
import json
import time
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

import transformer_csi_tuned as report_transformer
from csi_common import ensure_dir, save_json
from csi_training import get_device, set_seed
from mall_data import FloorPlan, Trace, build_scans, load_mall
from matched_benchmark import FOCUS_C, PointBootstrap

MODELS = ["knn", "rf", "report", "signal", "hybrid"]      # hybrid needs knn and signal before it
MIN_RSSI, HISTORY, MAX_SIGNALS, MAX_BEACONS = -100.0, 5, 64, 16
STRONG_BEACON = -80.0      # dBm
LIMIT, GAP = 4, 30.0       # two ways to limit scanning: only the first four Wi-Fi scans, or 30 s between two


# ---------------------------------------------------------------- splits and scans

WALK_IDS = 1_000_000                          # walk numbers of the k-th mall start at k times this
GAP_DAYS, MIN_TEST, MIN_FLOOR = 7, 10, 5      # days between visits, walks for a test, training walks on each floor tested


# Test walks on floors that the training walks cover, or nothing if there are too few.
def on_known_floors(traces: List[Trace], rest: List[int], test: List[int]) -> Tuple[List[int], List[int]]:
    seen = Counter(traces[i].floor for i in rest)
    test = [i for i in test if seen[traces[i].floor] >= MIN_FLOOR]
    return (rest, test) if len({traces[i].start for i in test}) >= MIN_TEST else ([], [])


# The first day after the longest break of at least a week, if most walks came before it.
def second_visit(traces: List[Trace]) -> str:
    if not all(t.day for t in traces):      # some recordings carry no date
        return ""
    days = sorted({t.day for t in traces})
    gap = lambda a, b: (date.fromisoformat(b) - date.fromisoformat(a)).days
    breaks = [(gap(a, b), b) for a, b in zip(days, days[1:]) if gap(a, b) >= GAP_DAYS and sum(t.day < b for t in traces) * 2 > len(traces)]
    return max(breaks)[1] if breaks else ""


# Training and test walks of the two tests that change something. Recordings that do not say which phone made
# them take no part in the phone test: they may come from the phone that is supposed to be new.
def set_apart(traces: List[Trace], split: str) -> Tuple[List[int], List[int]]:
    everyone = range(len(traces))
    if split == "later-visit":
        start = second_visit(traces)
        return [i for i in everyone if not start or traces[i].day < start], [i for i in everyone if start and traces[i].day >= start]
    named = Counter(t.phone for t in traces if t.phone != "unknown")
    usual = named.most_common(1)[0][0] if named else ""
    return [i for i in everyone if traces[i].phone == usual], [i for i in everyone if traces[i].phone not in {usual, "unknown"}]


def split_walks(traces: List[Trace], split: str, seed: int) -> Tuple[List[int], List[int], List[int]]:
    rng = np.random.default_rng(seed)
    if split in {"later-visit", "new-phone"}:
        rest, test = on_known_floors(traces, *set_apart(traces, split))
        if not test:
            return [], [], []
    else:
        test, rest = [], []
        for floor in sorted({t.floor for t in traces}):      # a fifth of the walks on every floor
            ids = rng.permutation([i for i, t in enumerate(traces) if t.floor == floor])
            n = max(1, round(len(ids) / 5))
            test += ids[:n].tolist()
            rest += ids[n:].tolist()
    rest = rng.permutation(rest).tolist()
    n_val = max(1, round(len(rest) / 8))
    originals = lambda ids: sorted(i for i in ids if not traces[i].copy_of)      # one recording appears twice
    return originals(rest[n_val:]), originals(rest[:n_val]), originals(test)


class Scans:
    """All scans of some walks: signal lists, true position, true floor, and which walk each belongs to.

    `views` lists which Wi-Fi scans to keep: None for all, a whole number for the first few (0: beacons alone),
    GAP for one every 30 s. Training uses all scans and beacons alone. The true position is known only between the
    first and the last waypoint; `marked` says which scans lie there, and `marked_only` keeps no others."""

    def __init__(self, traces: List[Trace], ids: List[int], vocab: Dict[str, int], floors: List[str], views=(None,), marked_only: bool = False):
        self.walk, self.time, self.xy, self.floor, self.marked, signals = [], [], [], [], [], []
        self.is_beacon = np.zeros(len(vocab), dtype=bool)
        self.is_beacon[[k for a, k in vocab.items() if a.startswith("beacon:")]] = True
        for i, view in [(i, v) for v in views for i in ids]:
            t = traces[i]
            for when, names, rssi, age in t.scans if view is None else build_scans(t, wifi_gap=view) if view == GAP else build_scans(t, view):
                known = [(vocab[a], r, g) for a, r, g in zip(names, rssi, age) if a in vocab]
                marked = t.waypoints[0, 0] - 1 <= when <= t.waypoints[-1, 0] + 1
                if not known or marked_only and not marked:      # says nothing about position
                    continue
                self.marked.append(marked)
                signals.append(np.array(sorted(known, key=lambda k: -k[1]), dtype=np.float32).reshape(-1, 3))
                self.walk.append(i)
                self.time.append(when)
                self.xy.append(t.position(when))
                self.floor.append(floors.index(t.floor))
        self.walk, self.time, self.marked = np.array(self.walk), np.array(self.time), np.array(self.marked, dtype=bool)
        self.xy, self.floor = np.array(self.xy, dtype=np.float32), np.array(self.floor, dtype=np.int64)
        self.signals, self.n_signals = signals, len(vocab)
        self.no_wifi = np.array([self.is_beacon[s[:, 0].astype(int)].all() for s in signals], dtype=bool)
        # 0 = has Wi-Fi, 1 = beacons with a strong one, 2 = weak beacons only. Each kind has its own usual error.
        self.kind = np.where(self.no_wifi, np.where([s[0, 1] >= STRONG_BEACON for s in signals], 1, 2), 0)

    def __len__(self):
        return len(self.walk)

    # The same scans without some of them, for scoring only.
    def only(self, rows: np.ndarray) -> "Scans":
        part = copy.copy(self)
        for name in ("walk", "time", "xy", "floor", "marked", "no_wifi", "kind"):
            setattr(part, name, getattr(self, name)[rows])
        part.signals = [s for s, keep in zip(self.signals, rows) if keep]
        return part

    # One row per scan, one column per signal source, 0 = not heard. A survey has thousands of sources, of which
    # a scan hears a few dozen, so the training scans are kept as a sparse table.
    def sparse_vectors(self) -> csr_matrix:
        ends = np.cumsum([0] + [len(s) for s in self.signals])
        every = np.concatenate(self.signals) if self.signals else np.zeros((0, 3), dtype=np.float32)
        return csr_matrix((np.clip((every[:, 1] - MIN_RSSI) / 70, 0.01, 1.2).astype(np.float32), every[:, 0].astype(np.int64), ends), shape=(len(self), self.n_signals))

    def vectors(self) -> np.ndarray:
        return self.sparse_vectors().toarray()

    # For each scan, the rows of the last HISTORY scans of the same walk (the first scan is repeated).
    def history(self) -> np.ndarray:
        first = np.zeros(len(self), dtype=int)
        for i in range(1, len(self)):
            first[i] = first[i - 1] if self.walk[i] == self.walk[i - 1] else i
        return np.stack([np.maximum(np.arange(len(self)) - back, first) for back in range(HISTORY - 1, -1, -1)], axis=1)

    # The strongest signals of each scan: id (0 = padding), and RSSI and age scaled to about 1.
    def tokens(self) -> Tuple[np.ndarray, np.ndarray]:
        size = MAX_SIGNALS + MAX_BEACONS
        ids, values = np.zeros((len(self), size), dtype=np.int64), np.zeros((len(self), size, 2), dtype=np.float32)
        for i, s in enumerate(self.signals):
            beacon = self.is_beacon[s[:, 0].astype(int)]
            s = np.concatenate([s[~beacon][:MAX_SIGNALS], s[beacon][:MAX_BEACONS]])
            ids[i, :len(s)] = s[:, 0] + 1
            values[i, :len(s), 0], values[i, :len(s), 1] = (s[:, 1] + 75) / 15, s[:, 2] / 5
        return ids, values


# Signal sources heard in at least `min_walks` training walks. Phones' personal hotspots come and go.
def build_vocab(traces: List[Trace], ids: List[int], min_walks: int) -> Dict[str, int]:
    count: Dict[str, int] = {}
    for i in ids:
        for a in {a for scan in traces[i].scans for a in scan[1]}:
            count[a] = count.get(a, 0) + 1
    return {a: k for k, a in enumerate(sorted(a for a, n in count.items() if n >= min_walks))}


# ---------------------------------------------------------------- models
# Each returns, for every scan: position, expected error in metres, and floor probabilities.

# Scans with Wi-Fi are compared with training scans that have Wi-Fi, and beacons alone with beacons alone.
def fit_knn(train: Scans, val: Scans, n_floors: int, seed: int, args, ks: List[int] = None):
    X = train.sparse_vectors()
    norm = np.sqrt(np.asarray(X.multiply(X).sum(axis=1), dtype=np.float32).ravel())
    pools = [np.flatnonzero(train.no_wifi == b) for b in (False, True)]
    pools = [pool if len(pool) > 40 else np.arange(len(train)) for pool in pools]
    tables = [X[pool] for pool in pools]

    def predict(scans: Scans, ks: List[int], hidden: np.ndarray = None):      # `hidden` marks training scans to leave out
        Q = scans.vectors()
        xy, floor = np.zeros((len(Q), 2)), np.zeros((len(Q), n_floors))
        for b, k in enumerate(ks):
            pool, k = pools[b], min(k, len(pools[b]) - 1)
            for rows in np.array_split(np.flatnonzero(scans.no_wifi == bool(b)), len(Q) // 500 + 1):
                if not len(rows):
                    continue
                sim = (tables[b] @ Q[rows].T).T / np.maximum(np.linalg.norm(Q[rows], axis=1)[:, None] * norm[pool][None], 1e-6)
                if hidden is not None:
                    sim[:, hidden[pool]] = -1
                best = np.argpartition(-sim, k, axis=1)[:, :k]
                w = np.maximum(np.take_along_axis(sim, best, 1), 1e-3) ** 8
                w /= w.sum(axis=1, keepdims=True)
                near = pool[best]
                for f in range(n_floors):
                    floor[rows, f] = (w * (train.floor[near] == f)).sum(axis=1)
                on = w * (train.floor[near] == floor[rows].argmax(axis=1)[:, None])      # average on one floor only
                xy[rows] = (train.xy[near] * on[:, :, None]).sum(axis=1) / on.sum(axis=1, keepdims=True)
        return xy, None, floor

    if ks is not None:                             # chosen before
        return (lambda s, hidden=None: predict(s, ks, hidden)), {"k": ks}
    choices = (3, 5, 10, 20, 40)
    errors = [np.linalg.norm(predict(val, [k, k])[0] - val.xy, axis=1) for k in choices]
    ks = [choices[int(np.argmin([e[val.no_wifi == b].mean() for e in errors]))] if (val.no_wifi == b).any() else 10 for b in (False, True)]
    return (lambda s: predict(s, ks)), {"k": ks}


def fit_rf(train: Scans, val: Scans, n_floors: int, seed: int, args):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestRegressor
    X = train.vectors()
    where = RandomForestRegressor(args.rf_trees, max_features=0.05, n_jobs=args.jobs, random_state=seed).fit(X, train.xy)
    which = ExtraTreesClassifier(args.rf_trees, n_jobs=args.jobs, random_state=seed).fit(X, train.floor)

    def predict(scans: Scans):
        Q, floor = scans.vectors(), np.zeros((len(scans), n_floors))
        floor[:, which.classes_] = which.predict_proba(Q)
        return where.predict(Q), None, floor

    return predict, {}


class SignalTransformer(nn.Module):
    """Reads a scan as a set of signals. Each signal is an access-point embedding plus its strength and age."""

    def __init__(self, n_signals: int, n_floors: int, d_model: int = 128, layers: int = 2, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.source = nn.Embedding(n_signals + 1, d_model, padding_idx=0)
        self.level = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, 2 * d_model))
        self.summary = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        block = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 3 + n_floors)

    def forward(self, ids: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        scale, shift = self.level(values).chunk(2, dim=-1)
        x = self.source(ids) * (1 + scale) + shift             # signal strength changes what the source says
        x = torch.cat([self.summary.expand(len(x), -1, -1), x], dim=1)
        hidden = torch.cat([torch.zeros_like(ids[:, :1], dtype=torch.bool), ids == 0], dim=1)
        return self.head(self.norm(self.encoder(x, src_key_padding_mask=hidden)[:, 0]))


# Hide signals at random and shift their strength, as other phones, crowds and replaced access points do.
def disturb(ids: torch.Tensor, values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    drop = torch.rand_like(values[:, :, 0]) < torch.rand(len(ids), 1, device=ids.device) * 0.5
    drop[:, 0] = False
    values = values.clone()
    values[:, :, 0] += torch.randn(len(ids), 1, device=ids.device) * 0.2 + torch.randn_like(values[:, :, 0]) * 0.2
    return ids.masked_fill(drop, 0), values


def fit_transformer(kind: str, train: Scans, val: Scans, n_floors: int, seed: int, args):
    device = get_device(args.cpu)
    set_seed(seed)
    centre, spread = train.xy.mean(axis=0), train.xy.std()

    def inputs(scans: Scans):
        if kind == "signal":
            return tuple(torch.from_numpy(a).to(device) for a in scans.tokens())
        return torch.from_numpy(scans.vectors()).to(device), torch.from_numpy(scans.history()).to(device)

    if kind == "signal":
        model, lr, decay, batch, epochs = SignalTransformer(train.n_signals, n_floors), 1e-3, 1e-2, 64, args.epochs or 40

        def call(data, rows, training):
            ids, values = data[0][rows], data[1][rows]
            used = max(1, int((ids != 0).sum(dim=1).max()))                      # skip empty columns
            return model(*(disturb if training else lambda *a: a)(ids[:, :used], values[:, :used]))
    else:
        model = report_transformer.build_model({**FOCUS_C, "input_dim": train.n_signals, "window_size": HISTORY, "num_classes": 3 + n_floors})
        lr, decay, batch, epochs = FOCUS_C["lr"], FOCUS_C["weight_decay"], FOCUS_C["batch_size"], args.epochs or 40
        call = lambda data, rows, training: model(data[0][data[1][rows]])
    model.to(device)
    data, data_val = inputs(train), inputs(val)
    xy = torch.from_numpy((train.xy - centre) / spread).float().to(device)
    floor = torch.from_numpy(train.floor).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    # Beacon-only scans are short, so they get batches of their own.
    groups = [torch.from_numpy(np.flatnonzero(train.no_wifi == b)).to(device) for b in (False, True)]
    steps = epochs * sum(-(-len(g) // batch) for g in groups)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=max(steps, 20), pct_start=0.1)      # fails on very short runs

    # Output: position, log of the expected error, floor scores.
    def loss_fn(out, rows):
        error = (out[:, :2] - xy[rows]).pow(2).sum(dim=1).add(1e-6).sqrt()
        log_b = out[:, 2].clamp(-5, 3)
        return (error * torch.exp(-log_b) + 2 * log_b).mean() + F.cross_entropy(out[:, 3:], floor[rows], label_smoothing=0.02)

    @torch.no_grad()
    def evaluate(data, n):
        model.eval()
        out = torch.cat([call(data, torch.arange(a, min(a + 512, n), device=device), False) for a in range(0, n, 512)])
        return (out[:, :2].cpu().numpy() * spread + centre, 2 * np.exp(out[:, 2].clamp(-5, 3).cpu().numpy()) * spread,
                torch.softmax(out[:, 3:], dim=1).cpu().numpy())

    best, history = (np.inf, 0, None), []
    for epoch in range(1, epochs + 1):
        model.train()
        batches = [b for g in groups for b in g[torch.randperm(len(g), device=device)].split(batch) if len(g)]
        for rows in (batches[i] for i in torch.randperm(len(batches)).tolist()):
            loss = loss_fn(call(data, rows, True), rows)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        pred, _, prob = evaluate(data_val, len(val))
        cost = np.linalg.norm(pred - val.xy, axis=1) + 15 * (prob.argmax(1) != val.floor)
        score = float(np.mean([cost[val.no_wifi == b].mean() for b in (False, True) if (val.no_wifi == b).any()]))
        history.append(round(score, 3))
        if score < best[0]:
            best = score, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best[2])
    found = lambda s: evaluate(inputs(s), len(s))
    found.weights = {"kind": kind, "state": {k: v.cpu() for k, v in best[2].items()}, "centre": centre.tolist(), "spread": float(spread), "n_signals": train.n_signals, "n_floors": n_floors}
    return found, {"epoch": best[1], "validation_score_by_epoch": history}


def fit(name: str, *data):
    return {"knn": fit_knn, "rf": fit_rf}[name](*data) if name in {"knn", "rf"} else fit_transformer(name, *data)


# ---------------------------------------------------------------- walking filter

class WalkableMap:
    """Half-metre grid of where people can walk: inside the floor outline and outside shops."""

    def __init__(self, plan: FloorPlan, cell: float = 0.5):
        from matplotlib.path import Path as Shape
        self.cell, self.low = cell, np.min([r.min(axis=0) for r in plan.outline], axis=0)      # the corner with the smallest x and y
        self.nx, self.ny = (np.ceil(([plan.width, plan.height] - self.low) / cell).astype(int) + 1).tolist()
        gx, gy = np.meshgrid(self.low[0] + (np.arange(self.nx) + 0.5) * cell, self.low[1] + (np.arange(self.ny) + 0.5) * cell, indexing="ij")
        points = np.column_stack([gx.ravel(), gy.ravel()])

        def inside(ring):                      # only cells in the shape's bounding box need checking
            near = np.flatnonzero(np.all((points >= ring.min(axis=0)) & (points <= ring.max(axis=0)), axis=1))
            out = np.zeros(len(points), dtype=bool)
            out[near] = Shape(ring).contains_points(points[near])
            return out

        free = np.any([inside(r) for r in plan.outline], axis=0)
        for ring in plan.holes + [r for _, rings in plan.units for r in rings]:
            free &= ~inside(ring)
        self.free = free.reshape(self.nx, self.ny)

    def allows(self, xy: np.ndarray) -> np.ndarray:
        i, j = np.floor((xy - self.low) / self.cell).astype(int).T
        ok = (i >= 0) & (j >= 0) & (i < self.nx) & (j < self.ny)
        ok[ok] = self.free[i[ok], j[ok]]
        return ok


Gait = Tuple[float, float, float, float]      # step length and its spread (a share of it); turn of the plan and its spread (radians)
USUAL_GAIT: Gait = (0.6, 0.2, 0.0, 0.2)


# Learn from the given walks how far a detected step goes and how far the floor plan is turned from north.
# Phones, walkers and plans differ too much for fixed values: a step is 0.6 m in the first two malls and 0.43 m
# in the third, whose plan is turned by 11 degrees.
def learn_gait(traces: List[Trace], ids: List[int]) -> Gait:
    middle = lambda v, low, high: (float(np.median(v)), float(np.clip(1.4826 * np.median(np.abs(v - np.median(v))), low, high)))
    lengths, turns = gait_of_walks(traces, ids)
    step, turn = USUAL_GAIT[:2], USUAL_GAIT[2:]
    if len(lengths) >= 5:
        length, spread = middle(np.array(lengths), 0, np.inf)
        step = length, float(np.clip(spread / length, 0.1, 0.3))
    if len(turns) >= 5:
        centre = np.angle(np.mean(turns))
        off, spread = middle(np.angle(np.array(turns) * np.exp(-1j * centre)), 0.1, 0.4)
        turn = float(centre + off), spread
    return (*step, *turn)


# For each walk: metres per step, and the direction of the plan's y axis from north as a point on the unit circle.
def gait_of_walks(traces: List[Trace], ids: List[int]) -> Tuple[List[float], List[complex]]:
    lengths, turns = [], []
    for i in ids:
        w, steps = traces[i].waypoints, traces[i].steps
        n = ((steps[:, 0] > w[0, 0]) & (steps[:, 0] <= w[-1, 0])).sum()
        if n >= 10:
            lengths.append(np.linalg.norm(np.diff(w[:, 1:], axis=0), axis=1).sum() / n)
        total = 0
        for (a, *start), (b, *end) in zip(w, w[1:]):      # heading of the steps against the straight line walked
            leg, here = np.subtract(end, start), (steps[:, 0] > a) & (steps[:, 0] <= b)
            if np.hypot(*leg) >= 3 and here.sum() >= 4:
                total += np.exp(1j * (np.arctan2(*leg) - steps[here, 2])).sum()
        if total:
            turns.append(total / abs(total))
    return lengths, turns


class MagneticMap:
    """Mean and spread of the magnetic field on a one-metre grid of each floor, from the training walks."""

    def __init__(self, traces: List[Trace], ids: List[int]):
        self.grids, away = {}, []
        for f in sorted({traces[i].floor for i in ids}):
            use = [i for i in ids if traces[i].floor == f and traces[i].magnetic is not None and len(traces[i].magnetic)]
            seen = {i: traces[i].magnetic[(traces[i].magnetic[:, 0] >= 0) & (traces[i].magnetic[:, 0] <= traces[i].waypoints[-1, 0])][::2] for i in use}
            use = [i for i in use if len(seen[i])]
            if len(use) < 3:
                continue
            at, value = np.concatenate([traces[i].position(seen[i][:, 0]) for i in use]), np.concatenate([seen[i][:, 1:] for i in use])
            walk = np.repeat(use, [len(seen[i]) for i in use])
            low = at.min(axis=0) - 3
            shape = tuple(np.ceil(at.max(axis=0) + 3 - low).astype(int))
            centres = np.stack(np.meshgrid(*[np.arange(n) + 0.5 for n in shape], indexing="ij"), axis=-1).reshape(-1, 2) + low
            tree, usual, spread = cKDTree(at), value.mean(axis=0), value.var(axis=0) + 4
            near, which = tree.query(centres, k=min(40, len(at)))
            w = (np.exp(-near ** 2 / 2) * (near < 2.5))[..., None]
            total = w.sum(axis=1)
            mean = ((w * value[which]).sum(axis=1) + 0.3 * usual) / (total + 0.3)      # the floor's average where nobody walked
            noise = ((w * (value[which] - mean[:, None]) ** 2).sum(axis=1) + 0.3 * spread) / (total + 0.3) + 4 + spread * np.exp(-total)
            self.grids[f] = low, np.array(shape), mean.reshape(*shape, 2), noise.reshape(*shape, 2), usual, spread
            # How far a whole walk lies above or below the other walks: phones are calibrated differently.
            near, which = tree.query(at, k=min(40, len(at)))
            w = (np.exp(-near ** 2 / 2) * (near < 2.5) * (walk[which] != walk[:, None]))[..., None]
            total, ok = w.sum(axis=1), w.sum(axis=(1, 2)) > 1
            off = value[ok] - (w * value[which]).sum(axis=1)[ok] / total[ok]
            away += [off[walk[ok] == i].mean(axis=0) for i in use if (walk[ok] == i).sum() >= 5]
        self.offset = np.mean(np.square(away), axis=0) if len(away) >= 5 else np.array([25.0, 25.0])      # variance

    def at(self, floor: str, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        low, shape, mean, noise, usual, spread = self.grids[floor]
        c = np.floor(xy - low).astype(int)
        ok = ((c >= 0) & (c < shape)).all(axis=1)[:, None]
        c = np.clip(c, 0, shape - 1)
        return np.where(ok, mean[c[:, 0], c[:, 1]], usual), np.where(ok, noise[c[:, 0], c[:, 1]], spread)


# Follow one walk. Particles move with each step and are re-weighted by each signal estimate. Returns the
# position at each requested time, using only what came before it. `gait` comes from learn_gait.
# With `magnetic`, each particle also learns how far this phone reads above or below the map.
def follow_walk(trace: Trace, when: np.ndarray, xy: np.ndarray, sigma: np.ndarray, maps: Dict[str, WalkableMap], floors: List[str],
                floor_prob: np.ndarray, ask: np.ndarray, setting: Dict, no_wifi: np.ndarray = None, gait: Gait = USUAL_GAIT,
                n: int = 500, seed: int = 0, magnetic: MagneticMap = None) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    out, out_floor = np.full((len(ask), 2), np.nan), np.full(len(ask), -1)
    moved_since, still = 1, 0.2                   # readings repeated while standing still say little that is new
    events = sorted([(t, 1, i) for i, t in enumerate(when)] + [(s[0], 0, i) for i, s in enumerate(trace.steps)] + [(t, 2, i) for i, t in enumerate(ask)])
    no_wifi = np.zeros(len(when), dtype=bool) if no_wifi is None else no_wifi
    p, floor_score, waiting = None, np.zeros(len(floors)), True      # waiting for the first Wi-Fi scan
    field = trace.magnetic if magnetic is not None and setting.get("magnetic") and trace.magnetic is not None else np.zeros((0, 3))
    reading = np.searchsorted(field[:, 0], trace.steps[:, 0], side="right") - 1      # the latest one at each step
    blind, before = not len(trace.steps), 0.0                        # a recording without motion data: anyone may be walking
    for t, kind, i in events:
        if kind == 1:
            floor_score += np.log(floor_prob[i] + 0.02)
            if p is None or (waiting and not no_wifi[i]):      # beacons can start a walk, but Wi-Fi starts it better
                waiting = bool(no_wifi[i])
                p = xy[i] + rng.normal(0, sigma[i] / 1.5, (n, 2))
                turn, length, w = rng.normal(gait[2], gait[3], n), gait[0] * np.maximum(rng.normal(1, gait[1], n), 0.2), np.full(n, 1 / n)
                off, unsure = np.zeros((n, 2)), np.tile(magnetic.offset, (n, 1)) if len(field) else np.zeros((n, 2))
                before = t
                continue
            if blind:
                p, moved_since, before = p + rng.normal(0, min(t - before, 10.0), (n, 2)), 1, t
            distance = np.linalg.norm(p - xy[i], axis=1)
            w = w * np.exp(-setting["trust"] * (1 if moved_since else still) * 2 * distance / sigma[i]) + 1e-300
            moved_since = 0
            w /= w.sum()
            if 1 / (w ** 2).sum() < n / 2:
                p, turn, length, w, off, unsure = resample(p, turn, length, w, off, unsure, rng)
        elif kind == 0 and p is not None:
            moved_since = 1
            angle = trace.steps[i, 2] + turn + rng.normal(0, 0.1, n)
            moved = p + length[:, None] * np.column_stack([np.sin(angle), np.cos(angle)]) + rng.normal(0, setting["drift"], (n, 2))
            if setting["walls"]:
                area = maps[floors[int(floor_score.argmax())]]
                hit = ~area.allows(moved) & area.allows(p)
                w = np.where(hit, w * 0.05, w)      # walking into a shop is unlikely, not impossible
                w /= w.sum()
            p = moved
            # Steps that share a time are the start of a run; only the last of them is where the phone is now.
            here, last = floors[int(floor_score.argmax())], i + 1 == len(trace.steps) or trace.steps[i + 1, 0] > t
            if len(field) and last and here in magnetic.grids and reading[i] >= 0 and t - field[reading[i], 0] < 1:
                mean, noise = magnetic.at(here, p)
                miss, total = field[reading[i], 1:] - mean - off, unsure + noise
                w = w * np.exp(-setting["magnetic"] / 2 * (miss ** 2 / total + np.log(total)).sum(axis=1)) + 1e-300
                w /= w.sum()
                gain = setting["magnetic"] * unsure / (setting["magnetic"] * unsure + noise)
                off, unsure = off + gain * miss, unsure * (1 - gain)
                if 1 / (w ** 2).sum() < n / 2:
                    p, turn, length, w, off, unsure = resample(p, turn, length, w, off, unsure, rng)
        elif kind == 2 and p is not None:
            out[i], out_floor[i] = (p * w[:, None]).sum(axis=0), floor_score.argmax()
    return out, out_floor


# Keep likely particles, drop unlikely ones, and spread the copies a little.
def resample(p, turn, length, w, off, unsure, rng):
    n = len(p)
    pick = np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n)) / n).clip(max=n - 1)
    return p[pick] + rng.normal(0, 0.15, (n, 2)), turn[pick] + rng.normal(0, 0.02, n), length[pick], np.full(n, 1 / n), off[pick], unsure[pick]


SETTINGS = [{"trust": a, "drift": b, "walls": c} for a in (0.15, 0.4, 1.0) for b in (0.1, 0.3, 0.6) for c in (False, True)]


# ---------------------------------------------------------------- scoring at waypoints

# Walk number, error, right floor?, estimate and time at each waypoint of one walk. Without a filter setting,
# the latest scan so far is the estimate. `signals` is time, position, uncertainty, floor probabilities and no-Wi-Fi of its scans.
def score_walk(i: int, t: Trace, signals, maps, floors, setting, gait, seed: int, magnetic) -> np.ndarray:
    when, xy, sigma, prob, no_wifi = signals
    ask = t.waypoints[:, 0]
    if setting is None:
        last = np.searchsorted(when, ask, side="right") - 1
        ok = last >= 0
        est, fl = np.full((len(ask), 2), np.nan), np.full(len(ask), -1)
        est[ok], fl[ok] = xy[last[ok]], prob[last[ok]].argmax(axis=1)
    else:
        est, fl = follow_walk(t, when, xy, sigma, maps, floors, prob, ask, setting, no_wifi, gait, seed=seed, magnetic=magnetic)
    ok = np.isfinite(est[:, 0])                    # nothing can be said before the first scan
    return np.column_stack([np.full(ok.sum(), i), np.linalg.norm(est - t.waypoints[:, 1:], axis=1)[ok], fl[ok] == floors.index(t.floor), est[ok], ask[ok]])


# The walks that have a scan, each with its own signals.
def walk_by_walk(traces, ids, scans: Scans, prediction, typical: List[float]) -> List[Tuple]:
    xy, sigma, prob = prediction
    sigma = np.asarray(typical)[scans.kind] if sigma is None else sigma
    found = ((i, np.flatnonzero(scans.walk == i)) for i in ids)
    return [(i, traces[i], (scans.time[m], xy[m], sigma[m], prob[m], scans.no_wifi[m])) for i, m in found if len(m)]


def score_walks(traces, ids, scans: Scans, prediction, typical: List[float], maps, floors, setting=None, gait=USUAL_GAIT, seed: int = 0, magnetic=None):
    rows = [score_walk(*w, maps, floors, setting, gait, seed, magnetic) for w in walk_by_walk(traces, ids, scans, prediction, typical)]
    return np.concatenate(rows) if rows else np.zeros((0, 6))


# Sum of errors and number of waypoints for each setting, over some walks.
def errors_of(walks: List[Tuple], settings: List[Dict], *rest) -> np.ndarray:
    return np.array([[(r := np.concatenate([score_walk(*w, *rest[:2], s, *rest[2:])[:, 1] for w in walks])).sum(), len(r)] for s in settings])


# Mean error of each setting over the walks of each case, added up over the cases.
def compare_settings(cases: List[List[Tuple]], settings: List[Dict], jobs: int, *rest) -> np.ndarray:
    slim = lambda w: (w[0], replace(w[1], wifi=[], scans=[], beacons=None), w[2])      # what the filter needs; less to send to other processes
    parts = [(c, [slim(w) for w in case[a:a + 8]]) for c, case in enumerate(cases) for a in range(0, len(case), 8)]
    done = Parallel(n_jobs=jobs)(delayed(errors_of)(walks, settings, *rest) for _, walks in parts)
    total = np.zeros((len(cases), len(settings), 2))
    for (c, _), d in zip(parts, done):
        total[c] += d
    return sum((t[:, 0] / t[:, 1] for t in total if t[0, 1]), np.zeros(len(settings)))


# The filter settings with the lowest error on validation walks, without and with the magnetic field.
def tune_filter(cases: List[List[Tuple]], jobs: int, maps, floors, gait: Gait, magnetic: MagneticMap) -> Dict[str, Dict]:
    cost = lambda options: compare_settings(cases, options, jobs, maps, floors, gait, 0, magnetic)
    options = SETTINGS + ([{**s, "magnetic": 0.1} for s in SETTINGS] if magnetic.grids else [])
    error = cost(options)
    plain = options[int(np.argmin(error[:len(SETTINGS)]))]
    if not magnetic.grids:
        return {"+walk": plain}
    best = options[len(SETTINGS) + int(np.argmin(error[len(SETTINGS):]))]
    last = [plain, best, {**best, "magnetic": 0.3}]      # plain: without the magnetic field after all
    return {"+walk": plain, "+walk+magnetic": last[int(np.argmin(cost(last)))]}


# Usual error of each kind of scan on validation walks.
def usual_errors(*cases: Tuple["Scans", Tuple]) -> List[float]:
    out = []
    for kind, (scans, p) in enumerate(cases):
        rows = (scans.kind == kind) & scans.marked
        out.append(float(np.linalg.norm(p[0] - scans.xy, axis=1)[rows].mean()) if rows.any() else 20.0)
    return out


# `share` of k-NN for scans with Wi-Fi and for beacons alone.
def mix(done: Dict, part: int, share: Tuple[float, float], no_wifi: np.ndarray):
    knn, signal = done["knn"][part], done["signal"][part]
    a = np.where(no_wifi, share[1], share[0])[:, None]
    return a * knn[0] + (1 - a) * signal[0], None, signal[2]


def run(args) -> List[Dict]:
    traces_all, plans = load_mall(Path(args.data_dir) if args.data_dir else None, Path(args.cache) if args.cache else None)
    out = Path(args.out_dir)
    ensure_dir(out / "predictions")
    save_json(out / "config.json", vars(args))
    scores: Dict[Tuple[str, str], List[np.ndarray]] = {}
    chosen, listing, asked_all = {}, [], {}
    for site in args.sites:
        traces = [t for t in traces_all if t.site == site]
        floors = sorted({t.floor for t in traces})
        clean = {f: WalkableMap(plans[site, f]) for f in floors}
        offset = WALK_IDS * args.sites.index(site)
        listing += [(offset + i, site, t.name, t.floor, t.phone, t.day) for i, t in enumerate(traces)]
        for split in args.splits:
            tr, va, te = split_walks(traces, split, args.split_seed)
            if args.development:
                te = va
            if not te:
                continue
            control = []
            if split == "later-visit":           # walks from the first visits, on the floors that were visited again
                rng = np.random.default_rng(args.split_seed)
                for f in sorted({traces[i].floor for i in te}):
                    there = [i for i in tr if traces[i].floor == f]
                    control += rng.permutation(there)[:len(there) // 5].tolist()
                control = sorted(control)
                tr = [i for i in tr if i not in set(control)]
            maps, gait, magnetic = copy.deepcopy(clean), learn_gait(traces, tr), MagneticMap(traces, tr)
            chosen.setdefault("gait", {})[f"{site}/{split}"] = gait
            # A plan that shuts out the people who walked there is wrong, so its walls are ignored.
            for f in floors:
                truth = [traces[i].waypoints[:, 1:] for i in tr if traces[i].floor == f]
                if truth and maps[f].allows(np.concatenate(truth)).mean() < 0.8:
                    print(f"{site} {f}: the floor plan does not fit the walks, so walls are ignored")
                    maps[f].free[:] = True
                    chosen.setdefault("walls_ignored", {}).setdefault(site, []).append(f)
            vocab = build_vocab(traces, tr, args.min_walks)
            if not vocab:
                raise SystemExit(f"{site}: no access point or beacon was heard in {args.min_walks} or more training walks")
            train = Scans(traces, tr, vocab, floors, views=(None, 0), marked_only=True)
            view = lambda ids, v=None: Scans(traces, ids, vocab, floors, views=(v,))
            val, val_few = view(va), view(va, LIMIT)
            tests = {split: (te, view(te)), f"{split}, Wi-Fi every 30 s": (te, view(te, GAP)), f"{split}, beacons only": (te, view(te, 0))}
            if split == "new-walk":
                tests["new-walk, four Wi-Fi scans"] = te, view(te, LIMIT)
            if control:
                tests["first visit again"] = control, view(control)
            tests = {k: v for k, v in tests.items() if len(v[1])}
            parts = [val, val_few] + [s for _, s in tests.values()]
            print(f"\n{site} {split}: walks {len(tr)}/{len(va)}/{len(te)} scans {len(train)}/{len(val)}/{len(tests[split][1]) if split in tests else 0} signal sources {len(vocab)}")
            done = {}
            for name in args.models:
                t0 = time.time()
                if name == "hybrid":
                    def best(b):                      # best share for scans with Wi-Fi (b=0) or without (b=1)
                        rows = (val_few.no_wifi if b else ~val.no_wifi) & parts[b].marked
                        if not rows.any():
                            return 0.5
                        error = lambda a: np.linalg.norm(mix(done, b, (a, a), parts[b].no_wifi)[0][rows] - parts[b].xy[rows], axis=1).mean()
                        return round(float(min(np.arange(0, 1.01, 0.1), key=error)), 1)
                    share = best(0), best(1)
                    predictions, choice = [mix(done, i, share, s.no_wifi) for i, s in enumerate(parts)], {"knn_share": share}
                else:
                    predict, choice = fit(name, train, Scans(traces, va, vocab, floors, views=(None, 0), marked_only=True), len(floors), args.seed, args)
                    predictions = [predict(s) for s in parts]
                    if hasattr(predict, "weights"):      # so that later questions do not need new training
                        ensure_dir(out / "models")
                        torch.save({**predict.weights, "vocab": vocab, "floors": floors}, out / "models" / f"{site}_{split}_{name}.pt")
                done[name] = predictions
                p_val, p_few = predictions[:2]
                typical = usual_errors((val, p_val), (val_few, p_few), (val_few, p_few))
                fit_seconds = time.time() - t0
                setting = tune_filter([walk_by_walk(traces, va, v, p, typical) for v, p in ((val, p_val), (val_few, p_few))], args.jobs, maps, floors, gait, magnetic)
                chosen[f"{site}/{split}/{name}"] = {**choice, "filter": setting, "typical_error": typical}
                saved = {"floors": floors}
                for (label, (ids, scans)), p in zip(tests.items(), predictions[2:]):
                    asked = sum(len(traces[i].waypoints) for i in ids)
                    for suffix, s in {"": None, **setting}.items():
                        r = score_walks(traces, ids, scans, p, typical, maps, floors, s, gait, magnetic=magnetic)
                        if not len(r):
                            continue
                        r[:, 0] += offset
                        scores.setdefault((label, name + suffix), []).append(r)
                        print(f"  {label:<30} {name + suffix:<20} median {np.median(r[:, 1]):5.2f} m  mean {r[:, 1].mean():5.2f}  90% {np.percentile(r[:, 1], 90):5.2f}  floor {r[:, 2].mean():.3f}  n={len(r)} of {asked} ({fit_seconds:.0f}s)", flush=True)
                    asked_all[label] = asked_all.get(label, 0) + (asked if name == args.models[0] else 0)
                    part = {"walk": np.array([traces[i].name for i in scans.walk]), "time": scans.time, "xy": p[0].astype(np.float32),
                            "sigma": np.asarray(typical)[scans.kind] if p[1] is None else p[1], "floor": p[2].astype(np.float32)}
                    saved.update(part if label == split else {f"{label}/{k}": v for k, v in part.items()})
                np.savez_compressed(out / "predictions" / f"{site}_{split}_{name}.npz", **saved)
    rows = []
    for (split, name), parts in scores.items():
        r = np.concatenate(parts)
        boot = PointBootstrap(np.unique(r[:, 0], return_inverse=True)[1], args.bootstrap)
        mean, low, high = boot.interval(r[:, 1])
        fl, fl_low, fl_high = boot.interval(r[:, 2])
        rows.append({"split": split, "method": name, "walks": len(np.unique(r[:, 0])), "waypoints": len(r), "waypoints_asked": asked_all[split], "median_m": float(np.median(r[:, 1])),
                     "mean_m": mean, "mean_low": low, "mean_high": high, "p90_m": float(np.percentile(r[:, 1], 90)),
                     "within_5m": float((r[:, 1] <= 5).mean()), "floor_accuracy": fl, "floor_low": fl_low, "floor_high": fl_high})
        np.save(out / "predictions" / f"scores_{split}_{name}.npy", r)
    save_json(out / "choices.json", chosen)
    with open(out / "walks.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("walk", "site", "name", "floor", "phone", "day")] + listing)
    if not rows:
        raise SystemExit("No split could be made: too few walks")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Split | Method | Walks | Median error, m | Mean error, m [95% CI] | 90% within, m | Within 5 m | Right floor [95% CI] |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {r['split']} | {r['method']} | {r['walks']} | {r['median_m']:.2f} | {r['mean_m']:.2f} [{r['mean_low']:.2f}, {r['mean_high']:.2f}] | {r['p90_m']:.2f} | "
              f"{r['within_5m']:.0%} | {r['floor_accuracy']:.1%} [{r['floor_low']:.1%}, {r['floor_high']:.1%}] |" for r in rows]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    return rows


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare indoor positioning methods on real shopping-mall walks")
    p.add_argument("--data-dir", help="Clone of indoor-location-competition-20 (not needed if --cache exists)")
    p.add_argument("--cache", help="File made by mall_data.py, or where to save one")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sites", nargs="+", default=["site1", "site2"])
    p.add_argument("--splits", nargs="+", choices=["new-walk", "later-visit", "new-phone"], default=["new-walk", "later-visit"])
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--min-walks", type=int, default=3, help="Ignore signal sources heard in fewer training walks")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--rf-trees", type=int, default=200)
    p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--development", action="store_true", help="Score the validation walks instead of the test walks, for trying out ideas")
    p.add_argument("--cpu", action="store_true")
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())

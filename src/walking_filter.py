from __future__ import annotations

# Follow a walk from position estimates, steps, the floor plan and the magnetic field, with a particle filter, and
# score it at the waypoints. Used by mall_positioning.py. Kept apart from the models because tuning runs in several
# processes, which then need not load PyTorch: on Windows, eight copies of it can use up the memory.
from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial import cKDTree

from mall_data import FloorPlan, Trace


class WalkableMap:
    """Half-metre grid of where people can walk: inside the floor outline and outside shops."""

    def __init__(self, plan: FloorPlan, cell: float = 0.5):
        from matplotlib.path import Path as Shape
        self.cell, self.low = cell, np.min([r.min(axis=0) for r in plan.outline], axis=0)      # the corner with the smallest x and y
        self.nx, self.ny = (np.ceil(([plan.width, plan.height] - self.low) / cell).astype(int) + 1).tolist()
        xs, ys = (self.low[k] + (np.arange(n) + 0.5) * cell for k, n in enumerate((self.nx, self.ny)))

        def cells(ring):                       # the cells in the shape's bounding box, and which of them lie inside it
            (x0, y0), (x1, y1) = ring.min(axis=0), ring.max(axis=0)
            box = slice(*np.searchsorted(xs, [x0, np.nextafter(x1, np.inf)])), slice(*np.searchsorted(ys, [y0, np.nextafter(y1, np.inf)]))
            gx, gy = np.meshgrid(xs[box[0]], ys[box[1]], indexing="ij")
            return box, Shape(ring).contains_points(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape) if gx.size else np.zeros(gx.shape, dtype=bool)

        self.free = np.zeros((self.nx, self.ny), dtype=bool)
        for ring in plan.outline:
            box, inside = cells(ring)
            self.free[box] |= inside
        for ring in plan.holes + [r for _, rings in plan.units for r in rings]:
            box, inside = cells(ring)
            self.free[box] &= ~inside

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


# What the filter and the magnetic map need of a recording; less to send to other processes.
def slim(t: Trace) -> Trace:
    return replace(t, wifi=[], scans=[], beacons=None)


# Sum of errors and number of waypoints for each setting, over some walks.
def errors_of(walks: List[Tuple], settings: List[Dict], *rest) -> np.ndarray:
    return np.array([[(r := np.concatenate([score_walk(*w, *rest[:2], s, *rest[2:])[:, 1] for w in walks])).sum(), len(r)] for s in settings])


# Mean error of each setting over the walks of each case, added up over the cases.
def compare_settings(cases: List[List[Tuple]], settings: List[Dict], jobs: int, *rest) -> np.ndarray:
    parts = [(c, [(i, slim(t), signals) for i, t, signals in case[a:a + 8]]) for c, case in enumerate(cases) for a in range(0, len(case), 8)]
    done = Parallel(n_jobs=jobs, max_nbytes=None)(delayed(errors_of)(walks, settings, *rest) for _, walks in parts)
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


# Metres from each waypoint of a walk to the nearest place where one of `ids` walked on that floor.
def distance_to_survey(t: Trace, traces: List[Trace], ids: List[int]) -> np.ndarray:
    path = [traces[i].position(np.arange(0, traces[i].waypoints[-1, 0] + 1, 1.0)) for i in ids if traces[i].floor == t.floor]
    return cKDTree(np.concatenate(path)).query(t.waypoints[:, 1:])[0] if path else np.full(len(t.waypoints), np.inf)


# Score one walk with a magnetic map made from the given training walks, and add the distance to the nearest of them.
def one_walk(i: int, t: Trace, signals, training: List[Trace], maps, floors, setting, gait) -> np.ndarray:
    magnetic = MagneticMap(training, list(range(len(training))))
    r = score_walk(i, t, signals, maps, floors, setting, gait, 0, magnetic)
    away = distance_to_survey(t, training, list(range(len(training))))
    return np.column_stack([r, np.interp(r[:, 5], t.waypoints[:, 0], away)])

from __future__ import annotations

# A small simulated building in the file format of indoorpos.py, to try the tool and to test it. Signals fade with
# distance and are blocked by floors, steps come from a simulated accelerometer, and the magnetic field changes from
# place to place. It is far simpler than a real building, so results on it show only that the tool works.
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Tuple

import numpy as np

from csi_common import ensure_dir

NODES = {"sw": (10, 9), "s": (30, 9), "se": (50, 9), "nw": (10, 31), "n": (30, 31), "ne": (50, 31)}
CORRIDORS = {"sw": ["s", "nw"], "s": ["sw", "se", "n"], "se": ["s", "ne"], "nw": ["sw", "n"], "n": ["nw", "ne", "s"], "ne": ["n", "se"]}
PLAN_TURN = np.radians(15)      # the plan's y axis is not north


def plan(floor: int) -> dict:
    box = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    names = [["Books", "Shoes", "Toys", "Pharmacy", "Bakery"], ["Cinema", "Games", "Sports", "Travel", "Coffee"]][floor % 2]
    rooms = [{"name": n, "shape": box(12 * i, 0, 12 * i + 12, 6)} for i, n in enumerate(names)]
    rooms += [{"name": "", "shape": box(12 * i, 34, 12 * i + 12, 40)} for i in range(5)] + [{"name": "Market", "shape": box(13, 12, 27, 28)}, {"name": "Lifts", "shape": box(33, 12, 47, 28)}]
    return {"outline": box(0, 0, 60, 40), "holes": [], "rooms": rooms}


class Waves:
    """A smooth random pattern over the floor."""

    def __init__(self, rng, size: float, scale: Tuple[float, float], n: int = 8):
        angle, length = rng.uniform(0, 2 * np.pi, n), rng.uniform(*scale, n)
        self.k = 2 * np.pi / length * np.array([np.cos(angle), np.sin(angle)])
        self.phase, self.size = rng.uniform(0, 2 * np.pi, n), size * np.sqrt(2 / n)

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        return self.size * np.sin(xy @ self.k + self.phase).sum(axis=1)


class World:
    def __init__(self, floors: int, seed: int):
        rng = np.random.default_rng(seed)
        place = lambda n: np.column_stack([rng.uniform(0, 60, (floors * n, 2)), np.repeat(np.arange(floors), n)])
        self.wifi, self.beacons = place(14), place(12)
        self.shadow = [[Waves(rng, 4, (8, 30)) for _ in s] for s in (self.wifi, self.beacons)]
        self.wifi[:, 1] *= 40 / 60
        self.beacons[:, 1] *= 40 / 60
        self.field = [(Waves(rng, 6, (4, 15)), Waves(rng, 5, (4, 15))) for _ in range(floors)]

    # Mean RSSI of every source of one kind at each position.
    def rssi(self, kind: str, floor: int, xy: np.ndarray) -> np.ndarray:
        at, shadow, power, fade = (self.wifi, self.shadow[0], -38, 28) if kind == "wifi" else (self.beacons, self.shadow[1], -58, 22)
        apart = np.sqrt(((xy[:, None] - at[None, :, :2]) ** 2).sum(axis=2) + (4 * (at[:, 2] - floor)) ** 2 + 1)
        return power - fade * np.log10(apart) - 15 * abs(at[:, 2] - floor) + np.column_stack([s(xy) for s in shadow])


def write(path: Path, header: List[str], rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])


def record(world: World, floor: int, folder: Path, rng, when: datetime, later: bool, known: bool = True) -> None:
    ensure_dir(folder)
    here = str(rng.choice(list(NODES)))
    path = [here]
    while len(path) < 5:                                     # do not turn back straight away
        path.append(str(rng.choice([n for n in CORRIDORS[path[-1]] if len(path) < 2 or n != path[-2]])))
    corners = np.array([NODES[n] for n in path], dtype=float) + rng.uniform(-1.5, 1.5, (len(path), 2))
    speed, step, wrong = rng.uniform(1.0, 1.4), rng.normal(0.65, 0.04), rng.normal(0, np.radians(4))
    legs = np.linalg.norm(np.diff(corners, axis=0), axis=1) / speed
    at_corner = np.concatenate([[0], np.cumsum(legs)])
    end = at_corner[-1]
    position = lambda t: np.column_stack([np.interp(t, at_corner, corners[:, k]) for k in (0, 1)])

    t = np.arange(0, end, 0.04)
    leg = np.clip(np.searchsorted(at_corner, t, side="right") - 1, 0, len(legs) - 1)
    d = np.diff(corners, axis=0)[leg]
    heading = np.arctan2(d[:, 0], d[:, 1]) - PLAN_TURN + wrong + np.radians(5) * np.sin(2 * np.pi * t / 40 + rng.uniform(0, 6))
    swing = 9.8 + 3 * np.sin(2 * np.pi * speed / step * t) + rng.normal(0, 0.3, len(t))
    up, across = (w(position(t)) + rng.normal(0, 3) for w in world.field[floor])
    up, across = up - 38, across + 28
    motion = np.column_stack([t, rng.normal(0, 0.3, (len(t), 2)), swing, np.zeros((len(t), 2)), -np.sin(heading / 2), np.cos(heading / 2),
                              -across * np.sin(heading), across * np.cos(heading), up])
    write(folder / "motion.csv", ["time", "ax", "ay", "az", "qx", "qy", "qz", "qw", "mx", "my", "mz"], np.round(motion, 4).tolist())

    signals = []
    for kind, gap, weakest in (("wifi", 3.0, -88), ("beacon", 0.7, -90)):
        times = np.arange(rng.uniform(0, 1), end, gap)
        level = world.rssi(kind, floor, position(times))
        level += rng.normal(0, 3, level.shape)
        for i, k in zip(*np.nonzero(level > weakest)):
            swapped = later and kind == "wifi" and k % 14 < 2          # a few access points were replaced before the later visit
            signals.append([round(times[i], 2), kind, f"{kind}-{k}{'-new' if swapped else ''}", round(level[i, k] - 2 * later, 1)])
    write(folder / "signals.csv", ["time", "kind", "id", "rssi"], sorted(signals))
    if known:
        write(folder / "waypoints.csv", ["time", "x", "y"], np.round(np.column_stack([at_corner, corners]), 2).tolist())
    else:
        write(folder / "true_positions.csv", ["time", "floor", "x", "y"], [[round(s, 1), f"F{floor + 1}", *p] for s, p in zip(np.arange(0, end, 1.0), np.round(position(np.arange(0, end, 1.0)), 2).tolist())])
    (folder / "info.json").write_text(json.dumps({"phone": "Simulated phone", "start": when.isoformat()}), encoding="utf-8")


# `walks` recordings with waypoints in `building`, a quarter of them from a visit ten days later, and one without in `lost`.
def simulate(building: Path, lost: Path = None, walks: int = 48, floors: int = 2, seed: int = 0) -> None:
    rng, world, first = np.random.default_rng(seed + 1), World(floors, seed), datetime(2026, 5, 4, 10, 0)
    for floor in range(floors):
        ensure_dir(building / f"F{floor + 1}")
        (building / f"F{floor + 1}" / "plan.json").write_text(json.dumps(plan(floor)), encoding="utf-8")
    for k in range(walks):
        later = k >= walks * 3 // 4
        record(world, k % floors, building / f"F{k % floors + 1}" / f"walk{k:02d}", rng, first + timedelta(days=10 * later, minutes=5 * k), later)
    if lost is not None:
        record(world, floors - 1, lost, rng, first + timedelta(days=10, hours=9), True, known=False)

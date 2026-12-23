from __future__ import annotations

# Read the Indoor Location Competition 2.0 sample data: phone recordings walked through two shopping malls
# in Hangzhou (https://github.com/location-competition/indoor-location-competition-20, MIT licence).
#
# Each trace is one walk on one floor. A surveyor tapped their true position at waypoints, in metres on the
# floor plan. This script keeps what a navigation app could use: Wi-Fi scans, iBeacon signals, and steps
# with a heading, worked out from the motion sensors.
import argparse
import json
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

CHINA = timezone(timedelta(hours=8))
MAX_SIGNAL_AGE = 10.0      # seconds; Android repeats old Wi-Fi results, and older ones describe earlier places


@dataclass
class Trace:
    site: str
    floor: str
    name: str
    phone: str
    day: str                       # local date
    start: float                   # Unix time in seconds; all other times are seconds from here
    waypoints: np.ndarray          # time, x, y
    scans: List[Tuple[float, List[str], np.ndarray, np.ndarray]] = field(default_factory=list)   # time, ids, RSSI, age
    steps: np.ndarray = None       # time, acceleration swing, heading (radians clockwise from map north)

    # True position at any time, assuming steady walking between waypoints.
    def position(self, t) -> np.ndarray:
        w = self.waypoints
        return np.stack([np.interp(t, w[:, 0], w[:, 1]), np.interp(t, w[:, 0], w[:, 2])], axis=-1)


# Heading of the top edge of a phone held flat, from Android's rotation vector.
def heading_from_rotation(v: np.ndarray) -> np.ndarray:
    x, y, z = v.T
    w = np.sqrt(np.maximum(0, 1 - x * x - y * y - z * z))
    return np.arctan2(2 * (x * y - z * w), 1 - 2 * (x * x + z * z))


# One row per step: time, swing in acceleration (longer steps swing more), heading.
def find_steps(acc: np.ndarray, rot: np.ndarray) -> np.ndarray:
    if len(acc) < 50 or len(rot) < 2:
        return np.zeros((0, 3))
    grid = np.arange(acc[0, 0], acc[-1, 0], 0.02)
    size = np.interp(grid, acc[:, 0], np.linalg.norm(acc[:, 1:4], axis=1))
    smooth = uniform_filter1d(size, 9)
    smooth = smooth - uniform_filter1d(smooth, 101)
    peaks, _ = find_peaks(smooth, distance=17, prominence=0.6)
    if not len(peaks):
        return np.zeros((0, 3))
    swing = np.array([np.ptp(smooth[max(0, p - 15):p + 15]) for p in peaks])
    h = heading_from_rotation(rot[:, 1:4])
    s, c = (np.interp(grid[peaks], rot[:, 0], uniform_filter1d(f(h), 15)) for f in (np.sin, np.cos))
    return np.column_stack([grid[peaks], swing, np.arctan2(s, c)])


def read_trace(path: Path) -> Trace:
    way, acc, rot, wifi, beacons, phone = [], [], [], defaultdict(list), [], "unknown"
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line[0] == "#":
                if "Model:" in line:
                    phone = line.split("Model:")[1].split("\t")[0].strip()
                continue
            a = line.rstrip("\n").split("\t")
            if len(a) < 4:
                continue
            kind = a[1]
            try:
                if kind == "TYPE_ACCELEROMETER":
                    acc.append((int(a[0]), float(a[2]), float(a[3]), float(a[4])))
                elif kind == "TYPE_ROTATION_VECTOR":
                    rot.append((int(a[0]), float(a[2]), float(a[3]), float(a[4])))
                elif kind == "TYPE_WIFI":
                    # The network name can contain tabs, so read from the end.
                    wifi[int(a[0])].append((a[-4], float(a[-3]), (int(a[0]) - int(a[-1])) / 1000))
                elif kind == "TYPE_BEACON":
                    beacons.append((int(a[0]), f"beacon:{a[2]}:{a[3]}:{a[4]}:{a[8] if len(a) > 8 else ''}", float(a[6])))
                elif kind == "TYPE_WAYPOINT":
                    way.append((int(a[0]), float(a[2]), float(a[3])))
            except (ValueError, IndexError):      # a few lines are cut short
                continue
    way = np.array(sorted(way), dtype=float)
    start = way[0, 0]
    rel = lambda rows: np.array(rows, dtype=float).reshape(-1, 4) - np.array([start, 0, 0, 0]) if rows else np.zeros((0, 4))
    acc, rot = rel(acc) / [1000, 1, 1, 1], rel(rot) / [1000, 1, 1, 1]
    way[:, 0] = (way[:, 0] - start) / 1000

    trace = Trace(path.parts[-4], path.parts[-3], path.stem, phone, datetime.fromtimestamp(start / 1000, CHINA).strftime("%Y-%m-%d"),
                  start / 1000, way, steps=find_steps(acc, rot))
    beacons.sort()
    b_time = np.array([b[0] for b in beacons])
    previous = -np.inf
    for t in sorted(wifi):
        seen: Dict[str, Tuple[float, float]] = {}
        for ap, rssi, age in wifi[t]:
            if age <= MAX_SIGNAL_AGE:
                seen[ap] = (rssi, max(age, 0.0))
        # Beacon signals heard since the last Wi-Fi scan join this one.
        for i in np.flatnonzero((b_time > previous) & (b_time <= t)) if len(b_time) else []:
            _, ident, rssi = beacons[i]
            seen[ident] = (rssi, (t - b_time[i]) / 1000)
        previous = t
        if seen:
            values = np.array(list(seen.values()), dtype=np.float32)
            trace.scans.append(((t - start) / 1000, list(seen), values[:, 0], values[:, 1]))
    return trace


# ---------------------------------------------------------------- floor plans

@dataclass
class FloorPlan:
    width: float
    height: float
    outline: List[np.ndarray]                      # outer rings of the floor, metres
    holes: List[np.ndarray]
    units: List[Tuple[str, List[np.ndarray]]]      # name and outer rings of each shop or service area


def read_floor_plan(folder: Path) -> FloorPlan:
    size = json.loads((folder / "floor_info.json").read_text(encoding="utf-8"))["map_info"]
    data = json.loads((folder / "geojson_map.json").read_text(encoding="utf-8"))
    features = (data[0] if isinstance(data, list) else data)["features"]

    def polygons(geometry):
        return geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]

    base = np.concatenate([np.array(p[0], dtype=float)[:, :2] for p in polygons(features[0]["geometry"])])
    low, high = base.min(axis=0), base.max(axis=0)
    metres = lambda ring: (np.array(ring, dtype=float)[:, :2] - low) / (high - low) * [size["width"], size["height"]]
    floor = polygons(features[0]["geometry"])
    return FloorPlan(size["width"], size["height"], [metres(p[0]) for p in floor], [metres(h) for p in floor for h in p[1:]],
                     [(str(f["properties"].get("name") or ""), [metres(p[0]) for p in polygons(f["geometry"])])
                      for f in features[1:] if f["geometry"]["type"] in {"Polygon", "MultiPolygon"}])


def load_mall(root: Path, cache: Path = None, jobs: int = None) -> Tuple[List[Trace], Dict[Tuple[str, str], FloorPlan]]:
    if cache is not None and Path(cache).exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    root = Path(root)
    base = root / "data" if (root / "data").exists() else root
    files = sorted(base.glob("*/*/path_data_files/*.txt"))
    if not files:
        raise SystemExit(f"No traces found under {base}. Expected <site>/<floor>/path_data_files/*.txt")
    with Pool(jobs) as pool:
        traces = pool.map(read_trace, files, chunksize=8)
    plans = {(p.parent.name, p.name): read_floor_plan(p) for p in sorted({f.parent.parent for f in files})}
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump((traces, plans), f)
    return traces, plans


def main():
    p = argparse.ArgumentParser(description="Read the mall recordings once and save them in a compact file")
    p.add_argument("--data-dir", required=True, help="Clone of indoor-location-competition-20")
    p.add_argument("--out", required=True, help="Output .pkl file")
    args = p.parse_args()
    import mall_data      # so that the saved file refers to this module by name, not to __main__
    traces, plans = mall_data.load_mall(Path(args.data_dir), Path(args.out))
    print(f"{len(traces)} walks on {len(plans)} floors, {sum(len(t.scans) for t in traces)} scans, "
          f"{sum(len(t.waypoints) for t in traces)} waypoints, {sum(t.waypoints[-1, 0] for t in traces) / 3600:.1f} hours")


if __name__ == "__main__":
    main()

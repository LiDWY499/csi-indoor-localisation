from __future__ import annotations

# Read the Indoor Location Competition 2.0 sample data: phone recordings walked through two shopping malls
# in Hangzhou (https://github.com/location-competition/indoor-location-competition-20, MIT licence).
#
# Each trace is one walk on one floor. A surveyor tapped their true position at waypoints, in metres on the
# floor plan. This script keeps what a navigation app could use: Wi-Fi scans, iBeacon signals, the magnetic
# field, and steps with a heading, worked out from the motion sensors.
import argparse
import json
import pickle
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

CHINA = timezone(timedelta(hours=8))
MAX_SIGNAL_AGE = 10.0      # seconds; Android repeats old Wi-Fi results, and older ones describe earlier places
BEACON_WINDOW = 4.0        # seconds of Bluetooth beacon readings averaged into one scan
CACHE_FORMAT = 4           # raise when Trace or the way scans and steps are made changes
WIFI_GAP = 3.0             # after this long without Wi-Fi, beacons alone make a scan, every two seconds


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
    wifi: List[Tuple[float, List[str], np.ndarray, np.ndarray]] = field(default_factory=list)    # the same, Wi-Fi only
    beacons: Tuple[np.ndarray, np.ndarray, np.ndarray] = None                                    # time, index into beacon_names, RSSI
    beacon_names: List[str] = field(default_factory=list)                                        # sorted
    copy_of: str = ""              # name of an identical recording earlier in the dataset
    steps: np.ndarray = None       # time, acceleration swing, heading (radians clockwise from map north)
    magnetic: np.ndarray = None    # time, vertical and horizontal strength in microtesla

    # True position at any time, assuming steady walking between waypoints.
    def position(self, t) -> np.ndarray:
        w = self.waypoints
        return np.stack([np.interp(t, w[:, 0], w[:, 1]), np.interp(t, w[:, 0], w[:, 2])], axis=-1)


# What the phone knew at each moment: every Wi-Fi scan with the beacons heard just before it, and beacons
# alone where Wi-Fi is missing. To act like a phone that limits scanning, `wifi_limit` keeps only the first Wi-Fi
# scans, and `wifi_gap` leaves at least that many seconds between two.
def build_scans(trace: Trace, wifi_limit: int = None, wifi_gap: float = 0.0) -> List[Tuple[float, List[str], np.ndarray, np.ndarray]]:
    wifi = []
    for scan in trace.wifi if wifi_limit is None else trace.wifi[:wifi_limit]:
        if not wifi or scan[0] - wifi[-1][0] >= wifi_gap:
            wifi.append(scan)
    when, ident, rssi = trace.beacons

    def heard(t):
        a, b = np.searchsorted(when, [t - BEACON_WINDOW, t], side="right")
        names, place = np.unique(ident[a:b], return_inverse=True)
        n = np.bincount(place, minlength=len(names))
        mean = lambda v: np.bincount(place, weights=v, minlength=len(names)) / np.maximum(n, 1)
        return [trace.beacon_names[k] for k in names], mean(rssi[a:b]), mean(t - when[a:b])

    scans = []
    for t, names, level, age in wifi:
        extra, b_level, b_age = heard(t)
        scans.append((t, names + extra, np.concatenate([level, b_level]).astype(np.float32), np.concatenate([age, b_age]).astype(np.float32)))
    wifi_times = np.array([s[0] for s in wifi])
    for t in np.arange(1.0, trace.waypoints[-1, 0] + 2, 2.0):
        last = np.searchsorted(wifi_times, t, side="right") - 1
        if last >= 0 and t - wifi_times[last] < WIFI_GAP:
            continue
        names, level, age = heard(t)
        if names:
            scans.append((float(t), names, level.astype(np.float32), age.astype(np.float32)))
    return sorted(scans, key=lambda s: s[0])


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
    steps = np.column_stack([grid[peaks], swing, np.arctan2(s, c)])
    # Walking is a rhythm. Single peaks come from turning or handling the phone while standing, so a step
    # only counts within a run of four. The first three of a run are known once the fourth arrives.
    runs = np.split(np.arange(len(steps)), np.flatnonzero(np.diff(steps[:, 0]) > 1.0) + 1)
    for run in runs:
        steps[run[:4], 0] = steps[run[3], 0] if len(run) >= 4 else np.nan
    return steps[np.isfinite(steps[:, 0])]


# Strength of the magnetic field along gravity and across it, five times a second, each value averaged over the
# 0.4 s before it. Both stay the same however the phone is turned; the direction of the field does not.
def magnetic_strength(mag: np.ndarray, rot: np.ndarray) -> np.ndarray:
    if len(mag) < 10 or len(rot) < 2:
        return np.zeros((0, 3))
    x, y, z = (np.interp(mag[:, 0], rot[:, 0], rot[:, k]) for k in (1, 2, 3))
    w = np.sqrt(np.maximum(0, 1 - x * x - y * y - z * z))
    up = np.column_stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)])
    vertical = (up * mag[:, 1:4]).sum(axis=1)
    horizontal = np.sqrt(np.maximum(0, (mag[:, 1:4] ** 2).sum(axis=1) - vertical ** 2))
    grid = np.arange(mag[0, 0] + 0.4, mag[-1, 0], 0.2)
    a, b = np.searchsorted(mag[:, 0], grid - 0.4, side="right"), np.searchsorted(mag[:, 0], grid, side="right")
    total = np.vstack([np.zeros(2), np.cumsum(np.column_stack([vertical, horizontal]), axis=0)])
    ok = b > a
    return np.column_stack([grid[ok], (total[b[ok]] - total[a[ok]]) / (b - a)[ok, None]])


def local_day(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, CHINA).strftime("%Y-%m-%d")


# Which phone made a recording: its model, or if that was removed, the names of its motion sensors. Phones
# with the same sensor names may still be different models.
def phone_of(header: List[str]) -> str:
    text = "".join(header)
    if "Model:" in text:
        return text.split("Model:")[1].split("\t")[0].strip()
    sensors = [line.split("\tname:")[1].split("\t")[0].strip() for kind in ("1", "4", "2") for line in header
               if f"type:{kind}\tname:" in line]
    return " / ".join(sensors) or "unknown"


def read_trace(path: Path) -> Trace:
    with open(path, encoding="utf-8", errors="replace") as f:
        return parse_trace(f, path.parts[-4], path.parts[-3], path.stem)


def parse_trace(lines: Iterable[str], site: str, floor: str, name: str, need_waypoints: bool = True) -> Trace:
    way, acc, rot, mag, wifi, beacons, header = [], [], [], [], defaultdict(list), [], []
    for line in lines:
        if line[0] == "#":
            header.append(line)
            continue
        a = line.rstrip("\r\n").split("\t")
        if len(a) < 4:
            continue
        kind = a[1]
        try:
            if kind == "TYPE_ACCELEROMETER":
                acc.append((int(a[0]), float(a[2]), float(a[3]), float(a[4])))
            elif kind == "TYPE_ROTATION_VECTOR":
                rot.append((int(a[0]), float(a[2]), float(a[3]), float(a[4])))
            elif kind == "TYPE_MAGNETIC_FIELD":
                mag.append((int(a[0]), float(a[2]), float(a[3]), float(a[4])))
            elif kind == "TYPE_WIFI":
                # The network name can contain tabs, so read from the end.
                wifi[int(a[0])].append((sys.intern(a[-4]), float(a[-3]), (int(a[0]) - int(a[-1])) / 1000))
            elif kind == "TYPE_BEACON":
                beacons.append((int(a[0]), f"beacon:{a[2]}:{a[3]}:{a[4]}:{a[8] if len(a) > 8 else ''}", float(a[6])))
            elif kind == "TYPE_WAYPOINT":
                way.append((int(a[0]), float(a[2]), float(a[3])))
        except (ValueError, IndexError):      # a few lines are cut short
            continue
    if len(way) < 2 and need_waypoints:
        raise ValueError(f"{site}/{floor}/{name}: fewer than two waypoints")
    if len(way) < 2:                              # a recording to locate: only its duration is known
        times = [r[0] for r in acc + rot + beacons] + list(wifi)
        if not times:
            raise ValueError(f"{name}: no signals or motion readings found")
        way = [(min(times), 0.0, 0.0), (max(times), 0.0, 0.0)]
    way = np.array(sorted(way), dtype=float)
    start = way[0, 0]
    rel = lambda rows: (np.array(rows, dtype=float).reshape(-1, 4) - [start, 0, 0, 0]) / [1000, 1, 1, 1]
    way[:, 0] = (way[:, 0] - start) / 1000
    scans = [((t - start) / 1000, seen) for t, seen in sorted(wifi.items())]
    return make_trace(site, floor, name, phone_of(header), start / 1000, local_day(start / 1000), way, rel(acc), rel(rot), rel(mag), scans,
                      [((t - start) / 1000, b, rssi) for t, b, rssi in sorted(beacons)])


# Put one recording together. All times are seconds from `start`, which is Unix time. `day` may be unknown (""). `wifi` lists each scan with its
# (access point, RSSI, age) readings, and `beacons` lists (time, beacon, RSSI) in order of time.
def make_trace(site: str, floor: str, name: str, phone: str, start: float, day: str, way: np.ndarray, acc: np.ndarray, rot: np.ndarray, mag: np.ndarray,
               wifi: List[Tuple[float, List[Tuple[str, float, float]]]], beacons: List[Tuple[float, str, float]]) -> Trace:
    trace = Trace(site, floor, name, phone, day, start, way, steps=find_steps(acc, rot), magnetic=magnetic_strength(mag, rot))
    trace.beacon_names = sorted({b[1] for b in beacons})
    code = {b: k for k, b in enumerate(trace.beacon_names)}
    trace.beacons = (np.array([b[0] for b in beacons], dtype=float), np.array([code[b[1]] for b in beacons], dtype=np.int32), np.array([b[2] for b in beacons], dtype=float))
    for t, readings in wifi:
        seen: Dict[str, Tuple[float, float]] = {ap: (rssi, max(age, 0.0)) for ap, rssi, age in readings if age <= MAX_SIGNAL_AGE}
        if seen:
            values = np.array(list(seen.values()), dtype=np.float32)
            trace.wifi.append((t, list(seen), values[:, 0], values[:, 1]))
    trace.scans = build_scans(trace)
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
    return parse_floor_plan(*((folder / name).read_text(encoding="utf-8") for name in ("floor_info.json", "geojson_map.json")))


def parse_floor_plan(floor_info: str, geojson: str) -> FloorPlan:
    size, data = json.loads(floor_info)["map_info"], json.loads(geojson)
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


# Some recordings appear twice under different names.
def mark_copies(traces: List[Trace]) -> None:
    first: Dict[Tuple[str, str, float], str] = {}
    for t in traces:
        original = first.setdefault((t.site, t.floor, t.start), t.name)
        t.copy_of = "" if original == t.name else original


def save_cache(path: Path, traces: List[Trace], plans: Dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"format": CACHE_FORMAT, "traces": traces, "plans": plans}, f)


def load_cache(path: Path) -> Tuple[List[Trace], Dict]:
    with open(path, "rb") as f:
        saved = pickle.load(f)
    if not isinstance(saved, dict) or saved.get("format") != CACHE_FORMAT:
        raise SystemExit(f"{path} was made by another version of mall_data.py. Delete it and make it again.")
    return saved["traces"], saved["plans"]


def load_mall(root: Path, cache: Path = None, jobs: int = None) -> Tuple[List[Trace], Dict[Tuple[str, str], FloorPlan]]:
    if cache is not None and Path(cache).exists():
        return load_cache(cache)
    root = Path(root)
    base = root / "data" if (root / "data").exists() else root
    files = sorted(base.glob("*/*/path_data_files/*.txt"))
    if not files:
        raise SystemExit(f"No traces found under {base}. Expected <site>/<floor>/path_data_files/*.txt")
    with Pool(jobs) as pool:
        traces = pool.map(read_trace, files, chunksize=8)
    mark_copies(traces)
    plans = {(p.parent.name, p.name): read_floor_plan(p) for p in sorted({f.parent.parent for f in files})}
    if cache is not None:
        save_cache(cache, traces, plans)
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

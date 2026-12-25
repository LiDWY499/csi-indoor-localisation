from __future__ import annotations

# Position a phone inside a building from ordinary signals: Wi-Fi, Bluetooth beacons, steps and the magnetic field.
#
#   try       make a small simulated building and run everything on it (no download)
#   check     read your recordings, and list what is missing
#   test      how accurate would it be? Whole walks are held out and compared with their true positions
#   fit       learn a building from all its walks and save the model
#   locate    follow a new recording with a saved model
#
# Recordings are walks through the building. While walking, the surveyor marks their true position now and then.
# docs/TOOL.md describes the files. The competition and MLoc formats are read as they are.
import argparse
import contextlib
import csv
import json
import pickle
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import mall_data
from csi_common import ensure_dir
from mall_data import FloorPlan, Trace, make_trace, mark_copies

MODEL_FORMAT = 1
MIN_WALKS, MIN_FLOOR_WALKS = 20, 5      # fewer walks than this cannot be tested


# ---------------------------------------------------------------- reading recordings

def read_table(path: Path, needed: List[str], optional: List[str] = ()) -> Dict[str, List[str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    if not rows:
        raise ValueError(f"{path}: no rows")
    missing = [c for c in needed if c not in rows[0]]
    if missing:
        raise ValueError(f"{path}: column {', '.join(missing)} not found. Expected {', '.join(needed)}")
    return {c: [r[c] for r in rows] for c in [*needed, *(c for c in optional if c in rows[0])]}


def numbers(path: Path, table: Dict[str, List[str]], names: List[str]) -> np.ndarray:
    try:
        out = np.array([[float(v) for v in table[c]] for c in names]).T
    except (TypeError, ValueError):
        raise ValueError(f"{path}: {', '.join(names)} must be numbers in every row") from None
    if not np.isfinite(out).all():
        raise ValueError(f"{path}: {', '.join(names)} must be numbers in every row")
    return out


# One recording in this tool's own format: a folder with signals.csv and, if there are any, waypoints.csv, motion.csv and info.json.
def read_walk(folder: Path, building: str, floor: str = "", need_waypoints: bool = True) -> Trace:
    info = json.loads((folder / "info.json").read_text(encoding="utf-8-sig")) if (folder / "info.json").exists() else {}
    path = folder / "signals.csv"
    s = read_table(path, ["time", "kind", "id", "rssi"], ["age"])
    level = numbers(path, s, ["time", "rssi"])
    age = numbers(path, s, ["age"])[:, 0] if "age" in s else np.zeros(len(level))
    unknown = set(s["kind"]) - {"wifi", "beacon"}
    if unknown:
        raise ValueError(f"{path}: kind must be wifi or beacon, not {sorted(unknown)[0]!r}")
    if (level[:, 1] > 0).any():
        raise ValueError(f"{path}: rssi must be in dBm, which is negative")
    motion = np.zeros((0, 10))
    if (folder / "motion.csv").exists():
        path = folder / "motion.csv"
        m = read_table(path, ["time", "ax", "ay", "az", "qx", "qy", "qz"], ["qw", "mx", "my", "mz"])
        turn = numbers(path, m, ["qx", "qy", "qz"])
        if "qw" in m:      # q and -q are the same rotation; the reader expects w >= 0
            turn = np.where(numbers(path, m, ["qw"]) < 0, -turn, turn)
        field = numbers(path, m, ["mx", "my", "mz"]) if {"mx", "my", "mz"} <= set(m) else np.full((len(turn), 3), np.nan)
        motion = np.column_stack([numbers(path, m, ["time", "ax", "ay", "az"]), turn, field])
        motion = motion[np.argsort(motion[:, 0], kind="stable")]
    if (folder / "waypoints.csv").exists():
        path = folder / "waypoints.csv"
        way = numbers(path, read_table(path, ["time", "x", "y"]), ["time", "x", "y"])
        way = way[np.argsort(way[:, 0], kind="stable")]
    elif need_waypoints:
        raise ValueError(f"{folder}: waypoints.csv is missing")
    else:                  # a recording to locate: the place is not known
        ends = np.concatenate([level[:, 0], motion[:, 0]])
        way = np.array([[ends.min(), 0, 0], [ends.max(), 0, 0]])
    if len(way) < 2:
        raise ValueError(f"{folder / 'waypoints.csv'}: at least two waypoints are needed")
    zero = way[0, 0]
    way[:, 0] -= zero
    motion[:, 0] -= zero
    scans, beacons = {}, []
    for (t, rssi), kind, name, old in zip(level, s["kind"], s["id"], age):
        if kind == "wifi":
            scans.setdefault(t - zero, []).append((name.strip(), rssi, old))
        else:
            beacons.append((t - zero, f"beacon:{name.strip()}", rssi))
    start = zero
    if "start" in info:
        when = datetime.fromisoformat(str(info["start"]))
        start = (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()
    has_field = np.isfinite(motion[:, 7:]).all(axis=1)
    return make_trace(building, floor, folder.name, str(info.get("phone") or "unknown"), start, way, motion[:, :4], motion[:, [0, 4, 5, 6]],
                      motion[has_field][:, [0, 7, 8, 9]], sorted(scans.items()), sorted(beacons))


# plan.json holds shapes in metres. Without a plan there are no walls, only the area that was walked.
def read_plan(folder: Path, traces: List[Trace]) -> FloorPlan:
    ring = lambda points: np.array([*points, points[0]], dtype=float)
    if (folder / "plan.json").exists():
        try:
            d = json.loads((folder / "plan.json").read_text(encoding="utf-8-sig"))
            outline = ring(d["outline"])
            return FloorPlan(*outline.max(axis=0), [outline], [ring(h) for h in d.get("holes", [])], [(str(u.get("name", "")), [ring(u["shape"])]) for u in d.get("rooms", [])])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise SystemExit(f"{folder / 'plan.json'} cannot be read ({type(e).__name__}: {e}). See docs/TOOL.md") from None
    if (folder / "floor_info.json").exists() and (folder / "geojson_map.json").exists():
        return mall_data.read_floor_plan(folder)
    xy = np.concatenate([t.waypoints[:, 1:] for t in traces])
    x1, y1 = np.maximum(xy.max(axis=0), 0) + 10
    x0, y0 = np.minimum(xy.min(axis=0), 0) - 10
    return FloorPlan(x1, y1, [ring([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])], [], [])


# All walks and floor plans of one building, and a note for each recording that could not be used.
def read_building(data: Path, name: str = None) -> Tuple[str, List[Trace], Dict, List[str]]:
    data = Path(data)
    if not data.is_dir():
        raise SystemExit(f"{data} is not a folder")
    base = data / "data" if (data / "data").is_dir() else data
    if any(base.glob("*/*/path_data_files/*.txt")):
        found = sorted({p.parts[-4] for p in base.glob("*/*/path_data_files/*.txt")})
        if name is None and len(found) > 1:
            raise SystemExit(f"{data} holds {len(found)} buildings. Choose one with --building: {', '.join(found[:20])}")
        name = name or found[0]
        if name not in found:
            raise SystemExit(f"No building {name!r} in {data}. Found: {', '.join(found[:20])}")
        files, read = sorted((base / name).glob("*/path_data_files/*.txt")), mall_data.read_trace
        floor_folders = {f.parent.parent.name: f.parent.parent for f in files}
    else:
        name = name or data.resolve().name
        files, read = sorted(p.parent for p in data.glob("*/*/signals.csv")), lambda f: read_walk(f, name, f.parent.name)
        if not files:
            raise SystemExit(f"No recordings found in {data}. Expected <floor>/<walk>/signals.csv, see docs/TOOL.md")
        floor_folders = {f.parent.name: f.parent for f in files}
    own = read is not mall_data.read_trace
    traces, notes = [], []
    for f in files:
        try:
            traces.append(read(f))
        except Exception as e:
            notes.append(str(e) if isinstance(e, ValueError) else f"{f}: {type(e).__name__}: {e}")
    if own:      # times may start at zero in every recording, so compare what was recorded
        seen = {}
        for k, t in enumerate(traces):
            t.copy_of = seen.setdefault((t.floor, t.waypoints.tobytes(), t.beacons[2].tobytes(), *(s[2].tobytes() for s in t.wifi)), t.name)
            t.copy_of = "" if t.copy_of == t.name else t.copy_of
            t.start += k * 1e-3
    else:
        mark_copies(traces)
    plans = {(name, k): read_plan(folder, [t for t in traces if t.floor == k]) for k, folder in floor_folders.items() if any(t.floor == k for t in traces)}
    return name, traces, plans, notes


# ---------------------------------------------------------------- check

def report(name: str, traces: List[Trace], plans: Dict, notes: List[str]) -> List[str]:
    from mall_positioning import WalkableMap, learn_gait
    lines = [f"Building {name}: {len(traces)} walks on {len(plans)} floors, {sum(t.waypoints[-1, 0] for t in traces) / 60:.0f} minutes"]
    advice = [f"Not used: {n}" for n in notes[:10]] + ([f"... and {len(notes) - 10} more"] if len(notes) > 10 else [])
    if len(traces) < MIN_WALKS:
        advice.append(f"At least {MIN_WALKS} walks are needed for a test.")
    for (_, floor), plan in sorted(plans.items()):
        here = [t for t in traces if t.floor == floor]
        minutes = sum(t.waypoints[-1, 0] for t in here) / 60
        heard = [sum(n.startswith("beacon:") for n in s[1]) for t in here for s in t.scans]
        lines.append(f"  {floor}: {len(here)} walks, {sum(len(t.waypoints) for t in here)} waypoints, {sum(len(t.wifi) for t in here) / max(minutes, 1e-9):.0f} Wi-Fi scans a minute, "
                     f"{np.mean(heard) if heard else 0:.1f} beacons a scan, steps in {sum(len(t.steps) > 0 for t in here)} walks, magnetic field in {sum(len(t.magnetic) > 0 for t in here)}")
        if len(here) < MIN_FLOOR_WALKS:
            advice.append(f"{floor}: fewer than {MIN_FLOOR_WALKS} walks. Record more, along the same corridors and in both directions.")
        if not (plan.units or plan.holes):
            advice.append(f"{floor}: the plan has no rooms or walls, so walls cannot help.")
        elif WalkableMap(plan).allows(np.concatenate([t.waypoints[:, 1:] for t in here])).mean() < 0.8:
            advice.append(f"{floor}: many waypoints lie inside rooms or outside the plan. Do the plan and the waypoints use the same metres?")
    if traces and np.median([t.waypoints[-1, 0] for t in traces]) > 3 * 3600:
        advice.append("A typical walk lasts more than three hours. Times must be in seconds.")
    if traces and np.mean([len(t.scans) == 0 for t in traces]) > 0.1:
        advice.append("More than a tenth of the walks have no usable signals.")
    if traces and not any(len(t.steps) for t in traces):
        advice.append("No steps were found. Without motion.csv the position is less steady.")
    elif traces:
        step, _, turn, _ = learn_gait(traces, list(range(len(traces))))
        lines.append(f"  A detected step covers {step:.2f} m, and the plan's y axis points {abs(np.degrees(turn)):.0f} degrees {'west' if turn > 0 else 'east'} of north")
        if not 0.3 < step < 1.0:
            advice.append(f"A step of {step:.2f} m is unusual. Check that x and y are in metres and the accelerometer includes gravity.")
    return lines + ([""] + [f"- {a}" for a in advice] if advice else ["  Nothing is missing."])


def check(args) -> None:
    print("\n".join(report(*read_building(args.data, args.building))))


# ---------------------------------------------------------------- test

def test(args) -> List[Dict]:
    import mall_positioning as mp
    name, traces, plans, notes = read_building(args.data, args.building)
    print("\n".join(report(name, traces, plans, notes)))
    few = Counter(t.floor for t in traces)
    traces = [t for t in traces if few[t.floor] >= MIN_FLOOR_WALKS]
    if len(traces) < MIN_WALKS:
        raise SystemExit(f"\nToo few walks to test: {len(traces)}, and {MIN_WALKS} are needed on floors with at least {MIN_FLOOR_WALKS}.")
    out = Path(args.out)
    ensure_dir(out)
    mall_data.save_cache(out / "walks.pkl", traces, plans)
    models = ["knn", "signal", "hybrid"] if args.transformer else ["knn"]
    print(f"\nTesting. This takes a minute for a small building and longer for a large one. Progress is written to {out / 'details.txt'}", flush=True)
    with open(out / "details.txt", "w", encoding="utf-8", buffering=1) as f, contextlib.redirect_stdout(f):
        rows = mp.run(mp.build_argparser().parse_args(["--cache", str(out / "walks.pkl"), "--out-dir", str(out), "--sites", name, "--splits", "new-walk", "later-visit", "new-phone",
                                                       "--models", *models, "--jobs", str(args.jobs)]))
    text = in_words(rows, models[-1])
    (out / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n" + "\n".join(text) + f"\n\nSaved in {out}")
    return rows


def in_words(rows: List[Dict], model: str) -> List[str]:
    by = {(r["split"], r["method"]): r for r in rows}
    names = [("new-walk", "Walks on the same days"), ("new-walk, limited Wi-Fi", "Phone that stops scanning Wi-Fi after four scans"), ("later-visit", "A visit at least a week later"), ("new-phone", "Another phone")]
    best = f"{model}+walk+magnetic" if ("new-walk", f"{model}+walk+magnetic") in by else f"{model}+walk"
    lines = ["# How accurate is it?", "", "Measured on walks the model never saw, at the marked positions. The first seconds of a walk, before any signal arrives, are not counted.", "", "| Test | Walks | Half within | 90 % within | Right floor |", "| --- | --- | --- | --- | --- |"]
    for split, label in names:
        if (split, best) in by:
            r = by[split, best]
            lines.append(f"| {label} | {r['walks']} | {r['median_m']:.1f} m | {r['p90_m']:.1f} m | {r['floor_accuracy']:.0%} |")
    lines += ["", "What each part adds, on walks from the same days:", "", "| Uses | Mean error [95 % interval] |", "| --- | --- |"]
    parts = [("Signals alone", ("new-walk", model)), ("+ steps and floor plan", ("new-walk", f"{model}+walk")), ("+ magnetic field", ("new-walk", f"{model}+walk+magnetic")),
             ("Only four Wi-Fi scans, with beacons", ("new-walk, limited Wi-Fi", best)), ("Only four Wi-Fi scans, without beacons", ("the same, beacons ignored", best))]
    lines += [f"| {label} | {by[k]['mean_m']:.1f} m [{by[k]['mean_low']:.1f}, {by[k]['mean_high']:.1f}] |" for label, k in parts if k in by]
    if ("later-visit", best) not in by:
        lines += ["", "All walks come from one visit. Signals change over weeks, so record a few walks on a later day before relying on these numbers."]
    return lines


# ---------------------------------------------------------------- fit and locate

def learn(name: str, traces: List[Trace], plans: Dict, jobs: int = -1, seed: int = 0) -> Dict:
    import mall_positioning as mp
    traces = [t for t in traces if not t.copy_of and t.scans]
    if len(traces) < 10:
        raise SystemExit(f"Too few walks to learn from: {len(traces)}, and 10 are needed.")
    order = np.random.default_rng(seed).permutation(len(traces)).tolist()
    n = max(2, round(len(order) / 6))
    va, tr, everyone = sorted(order[:n]), sorted(order[n:]), list(range(len(traces)))
    floors = sorted({t.floor for t in traces})
    maps = usable_maps(plans, name, floors, traces)
    # Choose with some walks set aside, then learn from all of them.
    vocab, gait, magnetic = mp.build_vocab(traces, tr, 3), mp.learn_gait(traces, tr), mp.MagneticMap(traces, tr)
    if not vocab:
        raise SystemExit("No access point or beacon was heard in three or more walks, so there is nothing to learn from.")
    scans = lambda ids, views: mp.Scans(traces, ids, vocab, floors, views=views)
    predict, choice = mp.fit("knn", scans(tr, (None, 0)), scans(va, (None, 0)), len(floors), seed, argparse.Namespace(jobs=jobs))
    cases = [(s, predict(s)) for s in (scans(va, (None,)), scans(va, (mp.LIMIT,)))]
    typical = mp.usual_errors(cases[0], cases[1], cases[1])
    setting = mp.tune_filter([mp.walk_by_walk(traces, va, *c, typical) for c in cases], jobs, maps, floors, gait, magnetic)
    return {"format": MODEL_FORMAT, "building": name, "floors": floors, "maps": maps, "k": choice["k"], "typical": typical, "filter": setting.get("+walk+magnetic", setting["+walk"]),
            "gait": mp.learn_gait(traces, everyone), "magnetic": mp.MagneticMap(traces, everyone), "vocab": mp.build_vocab(traces, everyone, 3), "walks": [replace(t, steps=np.zeros((0, 3)), magnetic=None) for t in traces]}


def usable_maps(plans, name, floors, traces) -> Dict:
    from mall_positioning import WalkableMap
    maps = {f: WalkableMap(plans[name, f]) for f in floors}
    for f in floors:
        if maps[f].allows(np.concatenate([t.waypoints[:, 1:] for t in traces if t.floor == f])).mean() < 0.8:
            print(f"{f}: the floor plan does not fit the walks, so walls are ignored")
            maps[f].free[:] = True
    return maps


# Time, floor and position every `every` seconds. Each position uses only what the phone had received by then.
def follow(model: Dict, walk: Trace, every: float = 1.0) -> List[Tuple[float, str, float, float]]:
    import mall_positioning as mp
    floors, walk.floor = model["floors"], model["floors"][0]      # a placeholder; the floor is worked out from the signals
    train = mp.Scans(model["walks"], list(range(len(model["walks"]))), model["vocab"], floors, views=(None, 0))
    scans = mp.Scans([walk], [0], model["vocab"], floors)
    if not len(scans):
        return []
    xy, _, prob = mp.fit_knn(train, train, len(floors), 0, None, ks=model["k"])[0](scans)
    ask = np.arange(0, max(walk.waypoints[-1, 0], scans.time[-1]) + every, every)
    est, floor = mp.follow_walk(walk, scans.time, xy, np.asarray(model["typical"])[scans.kind], model["maps"], floors, prob, ask, model["filter"], scans.no_wifi, model["gait"], magnetic=model["magnetic"])
    return [(float(t), floors[f], float(x), float(y)) for t, f, (x, y) in zip(ask, floor, est) if np.isfinite(x)]


def fit(args) -> None:
    name, traces, plans, notes = read_building(args.data, args.building)
    print("\n".join(report(name, traces, plans, notes)))
    model = learn(name, traces, plans, args.jobs)
    ensure_dir(Path(args.model).parent)
    with open(args.model, "wb") as f:
        pickle.dump(model, f)
    print(f"\nLearnt {name} from {len(model['walks'])} walks. Saved {args.model}")


def load_model(path: Path) -> Dict:
    with open(path, "rb") as f:
        model = pickle.load(f)
    if not isinstance(model, dict) or model.get("format") != MODEL_FORMAT:
        raise SystemExit(f"{path} was not made by this version of the tool. Run fit again.")
    return model


def locate(args) -> List[Tuple]:
    model, walk = load_model(args.model), Path(args.walk)
    if walk.suffix == ".txt":
        with open(walk, encoding="utf-8", errors="replace") as f:
            trace = mall_data.parse_trace(f, model["building"], "", walk.stem)
    else:
        try:
            trace = read_walk(walk, model["building"], need_waypoints=False)
        except (OSError, ValueError) as e:
            raise SystemExit(str(e)) from None
    found = follow(model, trace, args.every)
    if not found:
        raise SystemExit("None of the signals in this recording were heard when the building was surveyed.")
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("time", "floor", "x", "y")] + [(f"{t:.1f}", fl, f"{x:.2f}", f"{y:.2f}") for t, fl, x, y in found])
    t, fl, x, y = found[-1]
    print(f"{len(found)} positions saved in {args.out}. Last one: {fl}, x {x:.1f} m, y {y:.1f} m, {t:.0f} s after the start")
    return found


# ---------------------------------------------------------------- try

def try_it(args) -> None:
    from simulate_building import simulate
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty. Choose another folder with --out.")
    building, lost = out / "building", out / "new_recording"
    print("Simulating a building with two floors and 48 walks ...", flush=True)
    simulate(building, lost)
    test(argparse.Namespace(data=building, building=None, out=out / "test", transformer=False, jobs=args.jobs))
    fit(argparse.Namespace(data=building, building=None, model=out / "building.model", jobs=args.jobs))
    locate(argparse.Namespace(model=out / "building.model", walk=lost, out=out / "track.csv", every=1.0))
    print("\nThe signals are simulated, so these numbers say nothing about real buildings. To use your own recordings, copy the layout of"
          f"\n{building} and run:\n  indoorpos check --data YOUR_FOLDER\n  indoorpos test --data YOUR_FOLDER --out results")


def main(argv: List[str] = None) -> None:
    p = argparse.ArgumentParser(prog="indoorpos", description="Position a phone inside a building from Wi-Fi, Bluetooth beacons, steps and the magnetic field")
    sub = p.add_subparsers(dest="command", required=True)
    add = lambda name, func, text: (c := sub.add_parser(name, help=text, description=text), c.set_defaults(func=func))[0]
    data = lambda c: (c.add_argument("--data", required=True, help="Folder with the recordings, see docs/TOOL.md"), c.add_argument("--building", help="Which one, if the folder holds several"))
    jobs = lambda c: c.add_argument("--jobs", type=int, default=-1, help="Processes (default: one for each core)")
    c = add("try", try_it, "Make a small simulated building and run everything on it")
    c.add_argument("--out", default="indoorpos_try")
    jobs(c)
    data(add("check", check, "Read your recordings and list what is missing"))
    c = add("test", test, "Measure the accuracy on walks the model never saw")
    data(c)
    c.add_argument("--out", required=True, help="Folder for the results")
    c.add_argument("--transformer", action="store_true", help="Also train the Transformer; slower, and usually a little more accurate")
    jobs(c)
    c = add("fit", fit, "Learn a building from all its walks")
    data(c)
    c.add_argument("--model", required=True, help="File to save")
    jobs(c)
    c = add("locate", locate, "Follow a new recording")
    c.add_argument("--model", required=True, help="File made by fit. Only open files you trust: loading one can run code")
    c.add_argument("--walk", required=True, help="Folder of the recording, or a competition .txt file")
    c.add_argument("--out", default="track.csv")
    c.add_argument("--every", type=float, default=1.0, help="Seconds between positions")
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])

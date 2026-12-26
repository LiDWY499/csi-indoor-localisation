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
import io
import json
import pickle
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import mall_data
from csi_common import ensure_dir
from mall_data import FloorPlan, Trace, make_trace, mark_copies

MODEL_FORMAT = 2
MIN_WALKS, MIN_FLOOR_WALKS = 20, 5      # fewer walks than this cannot be tested
MAX_HOURS, MAX_SPAN = 2, 5000.0         # a longer recording or a larger floor means wrong units
KNOWN_WIFI = 0.6                        # below this share of strong Wi-Fi in the survey, positions failed in two of three malls


# ---------------------------------------------------------------- reading recordings

def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not a UTF-8 text file. Save it as UTF-8") from None


def read_json(path: Path) -> Dict:
    try:
        found = json.loads(read_text(path))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not valid JSON ({e})") from None
    if not isinstance(found, dict):
        raise ValueError(f"{path}: expected {{...}}")
    return found


def read_table(path: Path, needed: List[str], optional: List[str] = ()) -> Dict[str, List[str]]:
    rows = list(csv.DictReader(io.StringIO(read_text(path)), skipinitialspace=True))
    if not rows:
        raise ValueError(f"{path}: no rows")
    missing = [c for c in needed if c not in rows[0]]
    if missing:
        only = next(iter(rows[0])) or ""
        hint = next((f". Its columns are separated by {name}; use commas, and points in decimal numbers" for mark, name in ((";", "semicolons"), ("\t", "tabs")) if mark in only), "")
        raise ValueError(f"{path}: column {', '.join(missing)} not found{hint or '. Expected ' + ', '.join(needed)}")
    for n, r in enumerate(rows, 2):
        if None in r:
            raise ValueError(f"{path}: line {n} has more cells than the header. Decimal numbers need a point, not a comma")
    return {c: [r[c] for r in rows] for c in [*needed, *(c for c in optional if c in rows[0])]}


def numbers(path: Path, table: Dict[str, List[str]], names: List[str]) -> np.ndarray:
    out = np.empty((len(table[names[0]]), len(names)))
    for k, c in enumerate(names):
        for n, v in enumerate(table[c]):
            try:
                out[n, k] = float(v)
            except (TypeError, ValueError):
                out[n, k] = np.nan
            if not np.isfinite(out[n, k]):
                raise ValueError(f"{path}: line {n + 2}, {c}: {v!r} is not a number")
    return out


# One recording in this tool's own format: a folder with signals.csv and, if there are any, waypoints.csv, motion.csv and info.json.
def read_walk(folder: Path, building: str, floor: str = "", need_waypoints: bool = True) -> Trace:
    folder = Path(folder)
    if not (folder / "signals.csv").exists():
        raise ValueError(f"{folder}: signals.csv is missing")
    info = read_json(folder / "info.json") if (folder / "info.json").exists() else {}
    path = folder / "signals.csv"
    s = read_table(path, ["time", "kind", "id", "rssi"], ["age"])
    level = numbers(path, s, ["time", "rssi"])
    age = numbers(path, s, ["age"])[:, 0] if "age" in s else np.zeros(len(level))
    unknown = set(s["kind"]) - {"wifi", "beacon"}
    if unknown:
        raise ValueError(f"{path}: kind must be wifi or beacon, not {sorted(unknown, key=str)[0]!r}")
    if (level[:, 1] > 0).any():
        raise ValueError(f"{path}: rssi must be in dBm, which is negative")
    if np.median(age) > 100:
        raise ValueError(f"{path}: a typical age is {np.median(age):.0f}. It must be in seconds")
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
        weight = np.median(np.linalg.norm(motion[:, 1:4], axis=1))
        if not 7 < weight < 13:
            raise ValueError(f"{path}: the typical acceleration is {weight:.1f}. It must be in metres per second squared with gravity included, which gives about 9.8")
    if need_waypoints and not (folder / "waypoints.csv").exists():
        raise ValueError(f"{folder}: waypoints.csv is missing")
    if need_waypoints:
        path = folder / "waypoints.csv"
        way = numbers(path, read_table(path, ["time", "x", "y"]), ["time", "x", "y"])
        way = way[np.argsort(way[:, 0], kind="stable")]
        if len(way) < 2:
            raise ValueError(f"{path}: at least two waypoints are needed")
    else:                  # a recording to locate: the place is not known, or not to be looked at
        ends = np.concatenate([level[:, 0], motion[:, 0]])
        way = np.array([[ends.min(), 0, 0], [ends.max(), 0, 0]])
    everything = np.concatenate([level[:, 0], motion[:, 0], way[:, 0]])
    hours = (everything.max() - everything.min()) / 3600
    if hours > MAX_HOURS:
        raise ValueError(f"{folder}: the times span {hours:,.0f} hours. They must be in seconds, on the same clock in all files")
    zero = way[0, 0]
    way[:, 0] -= zero
    motion[:, 0] -= zero
    scans, beacons = {}, []
    for (t, rssi), kind, name, old in zip(level, s["kind"], s["id"], age):
        if kind == "wifi":
            scans.setdefault(t - zero, []).append((name.strip(), rssi, old))
        else:
            beacons.append((t - zero, f"beacon:{name.strip()}", rssi))
    start, day = 0.0, ""       # the clock may start anywhere, so without `start` the date is not known
    if info.get("start"):
        try:
            when = datetime.fromisoformat(str(info["start"]).replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"{folder / 'info.json'}: start must look like 2026-05-04T10:00:00, not {info['start']!r}") from None
        start, day = (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp(), when.date().isoformat()
    has_field = np.isfinite(motion[:, 7:]).all(axis=1)
    trace = make_trace(building, floor, folder.name, str(info.get("phone") or "unknown"), start, day, way, motion[:, :4], motion[:, [0, 4, 5, 6]],
                       motion[has_field][:, [0, 7, 8, 9]], sorted(scans.items()), sorted(beacons))
    trace.clock = zero
    return trace


# plan.json holds shapes in metres. Without a plan there are no walls, only the area that was walked.
def read_plan(folder: Path, traces: List[Trace]) -> FloorPlan:
    ring = lambda points: np.array([*points, points[0]], dtype=float)
    if (folder / "plan.json").exists():
        try:
            d = read_json(folder / "plan.json")
            outline = ring(d["outline"])
            return FloorPlan(*outline.max(axis=0), [outline], [ring(h) for h in d.get("holes", [])], [(str(u.get("name", "")), [ring(u["shape"])]) for u in d.get("rooms", [])])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise SystemExit(f"{folder / 'plan.json'} cannot be read ({type(e).__name__}: {e}). See docs/TOOL.md") from None
    if (folder / "floor_info.json").exists() and (folder / "geojson_map.json").exists():
        return mall_data.read_floor_plan(folder)
    xy = np.concatenate([t.waypoints[:, 1:] for t in traces])
    (x0, y0), (x1, y1) = xy.min(axis=0) - 10, xy.max(axis=0) + 10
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
        name = re.sub(r"[^\w .()-]", "_", name or data.resolve().name) or "building"
        files, read = sorted(p for p in data.glob("*/*/") if any((p / f).exists() for f in ("signals.csv", "waypoints.csv", "motion.csv", "info.json"))), lambda f: read_walk(f, name, f.parent.name)
        if not files:
            raise SystemExit(f"No recordings found in {data}. Expected <floor>/<walk>/signals.csv, see docs/TOOL.md")
        floor_folders = {f.parent.name: f.parent for f in files}
    own = read is not mall_data.read_trace
    traces, notes = [], []
    for f in files:
        try:
            traces.append(read(f))
        except Exception as e:
            text = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
            notes.append(text if str(f.name) in text else f"{f}: {text}")
    if own:      # times may start at zero in every recording, so compare what was recorded
        seen = {}
        for k, t in enumerate(traces):
            same = seen.setdefault((t.floor, *(np.round(a, 2).tobytes() for a in (t.waypoints, t.beacons[0], t.beacons[2])), *(np.round(x[2], 1).tobytes() for x in t.wifi)), t.name)
            t.copy_of = "" if same == t.name else same
            t.start += k * 1e-3
    else:
        mark_copies(traces)
    span = lambda ts: float(np.ptp(np.concatenate([t.waypoints[:, 1:] for t in ts]), axis=0).max())
    for k in floor_folders:
        here = [t for t in traces if t.floor == k]
        if here and span(here) > MAX_SPAN:
            raise SystemExit(f"The waypoints on {k} are {span(here):,.0f} apart. x and y must be in metres.")
    plans = {(name, k): read_plan(folder, [t for t in traces if t.floor == k]) for k, folder in floor_folders.items() if any(t.floor == k for t in traces)}
    return name, traces, plans, notes


# ---------------------------------------------------------------- check

def report(name: str, traces: List[Trace], plans: Dict, notes: List[str]) -> List[str]:
    from walking_filter import WalkableMap, gait_of_walks, learn_gait
    copies = [t for t in traces if t.copy_of]
    traces = [t for t in traces if not t.copy_of]
    lines = [f"Building {name}: {len(traces)} walks on {len({t.floor for t in traces})} floors, {sum(t.waypoints[-1, 0] for t in traces) / 60:.0f} minutes"]
    advice = [f"Not used: {n}" for n in notes[:10]] + ([f"... and {len(notes) - 10} more"] if len(notes) > 10 else [])
    advice += [f"{len(copies)} recordings are copies of others and are left out, for example {copies[0].name} of {copies[0].copy_of}."] if copies else []
    if len(traces) < MIN_WALKS:
        advice.append(f"At least {MIN_WALKS} walks are needed for a test.")
    for (_, floor), plan in sorted(plans.items()):
        here = [t for t in traces if t.floor == floor]
        if not here:
            continue
        minutes = sum(t.waypoints[-1, 0] for t in here) / 60
        heard = [sum(n.startswith("beacon:") for n in s[1]) for t in here for s in t.scans]
        lines.append(f"  {floor}: {len(here)} walks, {sum(len(t.waypoints) for t in here)} waypoints, {sum(len(t.wifi) for t in here) / max(minutes, 1e-9):.0f} Wi-Fi scans a minute, "
                     f"{np.mean(heard) if heard else 0:.1f} beacons a scan, steps in {sum(len(t.steps) > 0 for t in here)} walks, magnetic field in {sum(len(t.magnetic) > 0 for t in here)}")
        if len(here) < MIN_FLOOR_WALKS:
            advice.append(f"{floor}: fewer than {MIN_FLOOR_WALKS} walks. Record more, along the same corridors and in both directions.")
        if not (plan.units or plan.holes):
            advice.append(f"{floor}: the plan has no rooms or walls, so walls cannot help.")
        elif WalkableMap(plan).allows(np.concatenate([t.waypoints[:, 1:] for t in here])).mean() < 0.8:
            advice.append(f"{floor}: many waypoints lie inside rooms or outside the plan. Do the plan and the waypoints use the same metres and the same corner as zero?")
    if not traces:
        return lines + [""] + [f"- {a}" for a in advice]
    typical = lambda values: float(np.median(values)) if len(values) else 0.0
    speed = typical([np.linalg.norm(np.diff(t.waypoints[:, 1:], axis=0), axis=1).sum() / max(t.waypoints[-1, 0], 1e-9) for t in traces])
    if not 0.1 < speed < 4:
        advice.append(f"IMPORTANT: a typical walk covers {speed:.2g} m a second, which is not walking. Are x and y in metres, and times in seconds?")
    # Signals or motion outside the marked time: the files use different clocks, or the ends were not marked.
    outside = lambda t, when: float(np.mean((when < -2) | (when > t.waypoints[-1, 0] + 2))) if len(when) else 0.0
    for what, share in (("signals", typical([outside(t, np.concatenate([t.beacons[0], [w[0] for w in t.wifi]])) for t in traces])), ("steps", typical([outside(t, t.steps[:, 0]) for t in traces if len(t.steps)]))):
        if share > 0.15:
            advice.append(f"IMPORTANT: in a typical walk, {share:.0%} of the {what} were recorded before the first or after the last waypoint. All files of a recording need the same clock, and the start and end of the walk need a waypoint.")
    if np.mean([len(t.scans) == 0 for t in traces]) > 0.1:
        advice.append("More than a tenth of the walks have no usable signals.")
    if not any(t.wifi for t in traces):
        advice.append("There is no Wi-Fi in any walk.")
    elif typical([len(t.wifi) / max(t.waypoints[-1, 0], 1) for t in traces]) > 1:
        advice.append("There is more than one Wi-Fi scan a second. Give all access points of one scan the same time.")
    if not any(len(t.beacons[0]) for t in traces):
        advice.append("There are no beacons in any walk. Without them, accuracy suffers on phones that limit Wi-Fi scanning, and iPhones cannot be positioned.")
    if not any(len(t.steps) for t in traces):
        advice.append("No steps were found. Without a motion.csv that shows walking, the position is less steady.")
        return lines + [""] + [f"- {a}" for a in advice]
    lengths, turns = gait_of_walks(traces, list(range(len(traces))))
    if len(lengths) >= 5 and len(turns) >= 5:
        step, _, turn, _ = learn_gait(traces, list(range(len(traces))))
        lines.append(f"  A detected step covers {step:.2f} m, and the plan's y axis points {abs(np.degrees(turn)):.0f} degrees {'west' if turn > 0 else 'east'} of north")
        if abs(np.mean(turns)) < 0.7:
            advice.append("IMPORTANT: the direction of the steps does not match the marked route. x must grow to the right and y upwards on the plan. In images y grows downwards, so replace y with height minus y. If that is right already, check the clock and the rotation vector of motion.csv.")
        elif not 0.3 < step < 1.0:
            advice.append(f"A step of {step:.2f} m is unusual. Are x and y in metres, and are all corners marked?")
        # Within one leg the walker should head one way.
        steady = [abs(np.exp(1j * t.steps[on, 2]).mean()) for t in traces for a, b in zip(t.waypoints[:-1, 0], t.waypoints[1:, 0]) for on in [(t.steps[:, 0] > a) & (t.steps[:, 0] <= b)] if on.sum() >= 8]
        if len(steady) >= 5 and np.mean(np.array(steady) < 0.9) > 0.25:
            advice.append(f"IMPORTANT: the walker turned between two waypoints on {np.mean(np.array(steady) < 0.9):.0%} of the stretches. The tool assumes a straight line between waypoints, so mark every corner.")
    return lines + ([""] + [f"- {a}" for a in advice] if advice else ["  Nothing is missing."])


# Wrong units make the rest meaningless, and can use up all memory.
def stop_if_impossible(lines: List[str]) -> None:
    if any("is not walking" in line for line in lines):
        raise SystemExit("\nStopped: the units must be put right first.")


def check(args) -> None:
    print("\n".join(report(*read_building(args.data, args.building))))


# ---------------------------------------------------------------- test

def test(args) -> List[Dict]:
    import mall_positioning as mp
    name, traces, plans, notes = read_building(args.data, args.building)
    found = report(name, traces, plans, notes)
    print("\n".join(found))
    stop_if_impossible(found)
    traces = [t for t in traces if not t.copy_of]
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
        options = mp.build_argparser().parse_args(["--cache", str(out / "walks.pkl"), "--out-dir", str(out), "--splits", "new-walk", "later-visit", "new-phone",
                                                       "--models", *models, "--jobs", str(args.jobs)])
        options.sites = [name]
        rows = mp.run(options)
    text = in_words(rows, models[-1], traces)
    (out / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n" + "\n".join(text) + f"\n\nSaved in {out}")
    return rows


def in_words(rows: List[Dict], model: str, traces: List[Trace]) -> List[str]:
    import mall_positioning as mp
    by = {(r["split"], r["method"]): r for r in rows}
    names = [("new-walk", "Walks on the same days"), ("new-walk, Wi-Fi every 30 s", "The same, with Android's limit of one Wi-Fi scan every 30 s"), ("new-walk, beacons only", "The same, with beacons only (as on an iPhone)"),
             ("first visit again", "Control for the later visit: floors visited twice, first visit"), ("later-visit", "A visit at least a week later"), ("later-visit, Wi-Fi every 30 s", "The same, with Android's limit"), ("new-phone", "Another phone")]
    best = f"{model}+walk+magnetic" if ("new-walk", f"{model}+walk+magnetic") in by else f"{model}+walk"
    lines = ["# How accurate is it?", "", "Measured on walks the model never saw, at the marked positions. The first seconds of a walk, before any signal arrives, are not counted.", "", "| Test | Walks | Half within | 90 % within | Right floor |", "| --- | --- | --- | --- | --- |"]
    for split, label in names:
        if (split, best) in by:
            r = by[split, best]
            lines.append(f"| {label} | {r['walks']} | {r['median_m']:.1f} m | {r['p90_m']:.1f} m | {r['floor_accuracy']:.0%} |")
    lines += ["", "What each part adds, on walks from the same days:", "", "| Uses | Mean error [95 % interval] |", "| --- | --- |"]
    parts = [("Signals alone", ("new-walk", model)), ("+ steps and floor plan", ("new-walk", f"{model}+walk")), ("+ magnetic field", ("new-walk", f"{model}+walk+magnetic"))]
    lines += [f"| {label} | {by[k]['mean_m']:.1f} m [{by[k]['mean_low']:.1f}, {by[k]['mean_high']:.1f}] |" for label, k in parts if k in by]
    if ("new-walk", f"{model}+walk") in by and by["new-walk", f"{model}+walk"]["mean_m"] > by["new-walk", model]["mean_m"]:
        lines += ["", "**Steps made the position worse here.** Run `indoorpos check` and look at its remarks on steps, clocks and corners."]
    lines += ["", "These walks were recorded on the same days as the survey, often minutes after it. The later visit is closer to real use."]
    if ("later-visit", best) not in by:
        start = mp.second_visit(traces)
        n = sum(t.day >= start for t in traces) if start else 0
        lines[-1] += (" It could not be tested: " + ("some recordings carry no date (`start` in info.json)." if not all(t.day for t in traces) else
                      f"only {n} walks come from a visit at least a week later, and {mp.MIN_TEST} are needed, on floors with {mp.MIN_FLOOR} earlier walks." if n else "there is no visit at least a week after the others."))
    phones = Counter(t.phone for t in traces if t.phone != "unknown")
    if len(phones) > 1 and ("new-phone", best) not in by:
        lines += ["", f"Another phone could not be tested: {mp.MIN_TEST} walks by phones other than the usual one are needed, and there are {sum(phones.values()) - max(phones.values())}."]
    return lines


# ---------------------------------------------------------------- fit and locate

def learn(name: str, traces: List[Trace], plans: Dict, jobs: int = -1, seed: int = 0) -> Dict:
    import mall_positioning as mp
    import walking_filter as wf
    traces = [t for t in traces if not t.copy_of and t.scans]
    if len(traces) < 10:
        raise SystemExit(f"Too few walks to learn from: {len(traces)}, and 10 are needed.")
    order = np.random.default_rng(seed).permutation(len(traces)).tolist()
    n = max(2, round(len(order) / 6))
    va, tr, everyone = sorted(order[:n]), sorted(order[n:]), list(range(len(traces)))
    floors = sorted({t.floor for t in traces})
    maps = usable_maps(plans, name, floors, traces)
    # Choose with some walks set aside, then learn from all of them.
    vocab, gait, magnetic = mp.build_vocab(traces, tr, 3), wf.learn_gait(traces, tr), wf.MagneticMap(traces, tr)
    if not vocab:
        raise SystemExit("No access point or beacon was heard in three or more walks, so there is nothing to learn from.")
    scans = lambda ids, views, names=vocab, marked_only=False: mp.Scans(traces, ids, names, floors, views=views, marked_only=marked_only)
    predict, choice = mp.fit("knn", scans(tr, (None, 0), marked_only=True), scans(va, (None, 0), marked_only=True), len(floors), seed, argparse.Namespace(jobs=jobs))
    cases = [(s, predict(s)) for s in (scans(va, (None,)), scans(va, (mp.LIMIT,)))]
    typical = mp.usual_errors(cases[0], cases[1], cases[1])
    setting = wf.tune_filter([mp.walk_by_walk(traces, va, *c, typical) for c in cases], jobs, maps, floors, gait, magnetic)
    names = mp.build_vocab(traces, everyone, 3)
    survey = scans(everyone, (None, 0), names, True)
    survey.walk, survey.time = np.zeros(len(survey), dtype=int), np.zeros(len(survey))      # the model does not need to know who walked when
    return {"format": MODEL_FORMAT, "building": name, "floors": floors, "maps": maps, "k": choice["k"], "typical": typical, "filter": setting.get("+walk+magnetic", setting["+walk"]),
            "gait": wf.learn_gait(traces, everyone), "magnetic": wf.MagneticMap(traces, everyone), "vocab": names, "survey": survey, "walks": len(traces)}


def usable_maps(plans, name, floors, traces) -> Dict:
    from walking_filter import WalkableMap
    maps = {f: WalkableMap(plans[name, f]) for f in floors}
    for f in floors:
        if maps[f].allows(np.concatenate([t.waypoints[:, 1:] for t in traces if t.floor == f])).mean() < 0.8:
            print(f"{f}: the floor plan does not fit the walks, so walls are ignored")
            maps[f].free[:] = True
    return maps


# Time, floor and position every `every` seconds. Each position uses only what the phone had received by then.
def follow(model: Dict, walk: Trace, every: float = 1.0) -> List[Tuple[float, str, float, float]]:
    import mall_positioning as mp
    import walking_filter as wf
    floors, walk.floor = model["floors"], model["floors"][0]      # a placeholder; the floor is worked out from the signals
    survey = model["survey"]
    scans = mp.Scans([walk], [0], model["vocab"], floors)
    if not len(scans):
        return []
    xy, _, prob = mp.fit_knn(survey, survey, len(floors), 0, None, ks=model["k"])[0](scans)
    ask = np.arange(0, max(walk.waypoints[-1, 0], scans.time[-1]) + every, every)
    est, floor = wf.follow_walk(walk, scans.time, xy, np.asarray(model["typical"])[scans.kind], model["maps"], floors, prob, ask, model["filter"], scans.no_wifi, model["gait"], magnetic=model["magnetic"])
    return [(float(t), floors[f], float(x), float(y)) for t, f, (x, y) in zip(ask, floor, est) if np.isfinite(x)]


# The share of the 20 strongest access points of each scan that the survey knows. A low share means that the building's
# Wi-Fi has changed since. In 12 malls visited again, it was over 0.9 within a month and under 0.5 where positions failed.
def known_wifi(model: Dict, walk: Trace) -> float:
    shares = [np.mean([names[k] in model["vocab"] for k in np.argsort(-level)[:20]]) for _, names, level, _ in walk.wifi]
    return float(np.mean(shares)) if shares else np.nan


def fit(args) -> None:
    name, traces, plans, notes = read_building(args.data, args.building)
    found = report(name, traces, plans, notes)
    print("\n".join(found))
    stop_if_impossible(found)
    model = learn(name, traces, plans, args.jobs)
    ensure_dir(Path(args.model).parent)
    with open(args.model, "wb") as f:
        pickle.dump(model, f)
    print(f"\nLearnt {name} from {model['walks']} walks. Saved {args.model}")


def load_model(path: Path) -> Dict:
    if not Path(path).is_file():
        raise SystemExit(f"{path} not found. Make it with indoorpos fit.")
    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        raise SystemExit(f"{path} is not a model file ({type(e).__name__}).") from None
    if not isinstance(model, dict) or model.get("format") != MODEL_FORMAT:
        raise SystemExit(f"{path} was not made by this version of the tool. Run fit again.")
    return model


def locate(args) -> List[Tuple]:
    if args.every <= 0:
        raise SystemExit("--every must be more than 0 seconds.")
    model, walk = load_model(args.model), Path(args.walk)
    try:
        if walk.suffix == ".txt":
            with open(walk, encoding="utf-8", errors="replace") as f:
                trace = mall_data.parse_trace(f, model["building"], "", walk.stem, need_waypoints=False)
        else:
            trace = read_walk(walk, model["building"], need_waypoints=False)
    except (OSError, ValueError) as e:
        raise SystemExit(str(e)) from None
    found = follow(model, trace, args.every)
    if not found:
        raise SystemExit("None of the signals in this recording were heard when the building was surveyed.")
    ensure_dir(Path(args.out).parent)
    zero = getattr(trace, "clock", 0.0)      # give times on the recording's own clock
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("time", "floor", "x", "y")] + [(f"{zero + t:.1f}", fl, f"{x:.2f}", f"{y:.2f}") for t, fl, x, y in found])
    t, fl, x, y = found[-1]
    print(f"{len(found)} positions saved in {args.out}. Last one: {fl}, x {x:.1f} m, y {y:.1f} m")
    known = known_wifi(model, trace)
    if known < KNOWN_WIFI:
        print(f"WARNING: the survey knows only {known:.0%} of the strongest Wi-Fi signals in this recording. The building's Wi-Fi has probably changed, "
              "and positions can be far off. Survey the building again.")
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
    for stream in (sys.stdout, sys.stderr):      # floor names may hold letters that this terminal cannot show
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])

from __future__ import annotations

# Test the mall positioning models across many malls, with the full MLoc dataset (Hu et al., "Experience:
# Practical Indoor Localization for Malls", MobiCom 2022; https://github.com/kumius/MLoc).
#
#   inventory   list malls, floors, visits and phones. Reads only the start of each recording.
#   run         train and test on each mall in turn. Finished malls are kept, so it can be stopped and repeated.
#   summary     combine the malls. "run" also does this after every mall.
#   explain     why are later visits and other phones worse? For each finished mall: were the test points on
#               ground the training walks had covered, are the signals still the known ones, and do the errors
#               share one direction, as they would if the floor plan had moved?
#
# --data is the downloaded .zip, read without unpacking it, or a folder that holds the unpacked files.
#
# - A model is trained and tested within one mall, because malls share no signals.
# - Uncertainty is measured across malls, not walks: the question is how well this works in the next mall.
# - Malls with fewer than 20 walks, and floors with fewer than 5, are left out and listed.
# - summary.md covers all malls, summary_selected.md leaves out the three that the method was developed on.
# - mall_studies.py adds tests that ask what the accuracy depends on.
import argparse
import csv
import io
import json
import os
import re
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

import mall_data
from csi_common import ensure_dir, save_json
from mall_data import FloorPlan, Trace, mark_copies, parse_floor_plan, parse_trace, phone_of

METHOD_VERSION = 5               # raise when results from before a change must not be mixed with new ones
MIN_WALKS, MIN_FLOOR_WALKS = 20, 5
EARLIEST = 1420070400            # 1 January 2015; an earlier clock is wrong and would look like another visit
SPLITS = ["new-walk", "later-visit", "new-phone"]
# The method was developed on validation walks of these malls: the two Hangzhou malls and the MLoc sample.
DEVELOPMENT = ["5dd3d7732a57a34356595932", "5dbc1d84c1eb61796cf7c010", "5d2709d903f801723c32c70f"]
WALK = re.compile(r"(?:^|/)([^/]+)/([^/]+)/path_data_files/([^/]+)\.txt$")


# ---------------------------------------------------------------- reading a zip or a folder

# Each process needs its own handle. A worker that uses one inherited from its parent shares the position in
# the file with the other workers, and they read each other's data.
_open_zips: Dict[Tuple[int, str], zipfile.ZipFile] = {}


def open_text(source: str, member: str):
    if Path(source).is_dir():
        return open(Path(source) / member, encoding="utf-8", errors="replace")
    key = os.getpid(), source
    if key not in _open_zips:
        _open_zips[key] = zipfile.ZipFile(source)
    return io.TextIOWrapper(_open_zips[key].open(member), encoding="utf-8", errors="replace")


def list_members(source: str) -> List[str]:
    if Path(source).is_dir():
        return sorted(p.relative_to(source).as_posix() for p in Path(source).rglob("*") if p.is_file())
    if not zipfile.is_zipfile(source):
        raise SystemExit(f"{source} is neither a folder nor a .zip file. Unpack it and give the folder instead.")
    with zipfile.ZipFile(source) as z:
        return sorted(n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n)


# (member, site, floor, name) for every recording.
def list_walks(members: List[str]) -> List[Tuple[str, str, str, str]]:
    walks = [(m, *hit.groups()) for m in members if (hit := WALK.search(m)) and not hit.group(3).startswith(".")]
    if not walks:
        raise SystemExit("No recordings found. Expected <site>/<floor>/path_data_files/<walk>.txt")
    return walks


# ---------------------------------------------------------------- inventory

@dataclass
class Visit:                     # as much of a recording as the splits need
    site: str
    floor: str
    name: str
    phone: str
    day: str
    start: float
    copy_of: str = ""


def read_header(task) -> Visit:
    source, (member, site, floor, name) = task
    header, first = [], None
    try:
        with open_text(source, member) as f:
            for line in f:
                if line[0] == "#":
                    header.append(line)
                elif "TYPE_WAYPOINT" in line:
                    first = int(line.split("\t")[0])
                    break
    except Exception:                            # listed as unreadable below
        first = None
    if first is None or first / 1000 < EARLIEST:
        return Visit(site, floor, name, "unreadable", "", 0.0)
    return Visit(site, floor, name, phone_of(header), mall_data.local_day(first / 1000), first / 1000)


def usable(visits: List) -> List:
    floors = Counter(v.floor for v in visits if not v.copy_of)
    return [v for v in visits if floors[v.floor] >= MIN_FLOOR_WALKS]


def take_inventory(source: str, out: Path, jobs: int) -> Dict[str, List[Visit]]:
    saved = out / "inventory.csv"
    if saved.exists():
        with open(saved, newline="", encoding="utf-8") as f:
            visits = [Visit(**{**r, "start": float(r["start"])}) for r in csv.DictReader(f)]
    else:
        members = list_members(source)
        walks = list_walks(members)
        other = [m for m in members if m.lower().endswith(".txt") and not WALK.search(m)]
        if other:
            print(f"NOTE: {len(other)} text files are not where recordings are expected, for example {other[0]}")
        with get_context("spawn").Pool(jobs) as pool:      # a forked copy of a process that runs PyTorch threads can hang
            visits = pool.map(read_header, [(source, w) for w in walks], chunksize=32)
        mark_copies([v for v in visits if v.phone != "unreadable"])
        with open(saved, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["site", "floor", "name", "phone", "day", "start", "copy_of"])
            w.writeheader()
            w.writerows(vars(v) for v in visits)
    malls = defaultdict(list)
    for v in visits:
        if v.phone != "unreadable":
            malls[v.site].append(v)
    return dict(malls)


# Which tests each mall allows, from the same rules the benchmark uses.
def possible_tests(visits: List[Visit], seed: int = 0) -> Dict[str, int]:
    from mall_positioning import split_walks
    kept = usable(visits)
    return {s: len(split_walks(kept, s, seed)[2]) if len(kept) >= MIN_WALKS else 0 for s in SPLITS}


def inventory(args) -> None:
    out = Path(args.out_dir)
    ensure_dir(out)
    malls = take_inventory(args.data, out, args.jobs)
    lines = ["| Mall | Floors | Walks | Days | Phones | Test walks: new walk | Later visit | New phone |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    totals = Counter()
    for site, visits in sorted(malls.items()):
        n = possible_tests(visits)
        totals.update(s for s in SPLITS if n[s])
        lines.append(f"| {site} | {len({v.floor for v in visits})} | {len(visits)} | {len({v.day for v in visits})} | {len({v.phone for v in visits})} | "
                     + " | ".join(str(n[s] or "-") for s in SPLITS) + " |")
    phones = defaultdict(list)
    for v in (v for visits in malls.values() for v in visits):
        phones[v.phone].append(v)
    lines += ["", "| Phone (sensor names) | Walks | Malls | First day | Last day |", "| --- | --- | --- | --- | --- |"]
    for phone, seen in sorted(phones.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"| {phone} | {len(seen)} | {len({v.site for v in seen})} | {min(v.day for v in seen)} | {max(v.day for v in seen)} |")
    with open(out / "inventory.csv", newline="", encoding="utf-8") as f:
        unread = sum(r["phone"] == "unreadable" for r in csv.DictReader(f))
    lines += ["", f"{len(malls)} malls, {sum(map(len, malls.values()))} walks, {len(set(phones) - {'unknown'})} kinds of phone, {unread} recordings that cannot be used. "
              f"Malls that allow each test: new walk {totals['new-walk']}, later visit {totals['later-visit']}, new phone {totals['new-phone']}.",
              "Phones are told apart by the names of their motion sensors, so two models with the same sensors count as one kind."]
    (out / "inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- one mall

def read_walk(task):
    source, (member, site, floor, name) = task
    try:
        with open_text(source, member) as f:
            trace = parse_trace(f, site, floor, name)
        if trace.start < EARLIEST:
            raise ValueError("the clock is wrong")
        return trace
    except Exception as e:                       # keep going, but say which recordings could not be read
        return f"{member}: {e}"


# A floor plan, or an open rectangle around the walks if there is none that can be read.
def read_plan(source: str, folder: str, members: set, walks: List[Trace]) -> Tuple[FloorPlan, str]:
    try:
        parts = []
        for name in ("floor_info.json", "geojson_map.json"):
            if f"{folder}/{name}" not in members:
                raise FileNotFoundError(name)
            with open_text(source, f"{folder}/{name}") as f:
                parts.append(f.read())
        return parse_floor_plan(*parts), ""
    except Exception as e:
        w, h = np.max([t.waypoints[:, 1:].max(axis=0) for t in walks], axis=0) + 5
        box = np.array([[0, 0], [w, 0], [w, h], [0, h], [0, 0]], dtype=float)
        return FloorPlan(float(w), float(h), [box], [], []), f"{folder}: no floor plan ({type(e).__name__}: {e}), so no walls are used"


def prepare(source: str, site: str, members: List[str], cache: Path, jobs: int) -> Tuple[List[Trace], List[str]]:
    tasks = [w for w in list_walks(members) if w[1] == site]
    with get_context("spawn").Pool(jobs) as pool:
        results = pool.map(read_walk, [(source, w) for w in tasks], chunksize=4)
    notes = [r for r in results if isinstance(r, str)]
    traces = [r for r in results if not isinstance(r, str)]
    if len(notes) > 0.1 * len(results):          # a few broken recordings are normal, many are a fault here
        raise RuntimeError(f"{len(notes)} of {len(results)} recordings could not be read, for example {notes[0]}")
    mark_copies(traces)
    kept = usable(traces)
    notes += [f"{site}/{f}: left out, only {n} walks" for f, n in sorted(Counter(t.floor for t in traces).items()) if f not in {t.floor for t in kept}]
    folders = {(s, f): m.rsplit("/path_data_files/", 1)[0] for m, s, f, _ in tasks}
    plans, everything = {}, set(members)
    for floor in sorted({t.floor for t in kept}):
        plans[site, floor], note = read_plan(source, folders[site, floor], everything, [t for t in kept if t.floor == floor])
        notes += [note] if note else []
    mall_data.save_cache(cache, kept, plans)
    return kept, notes


def describe(traces: List[Trace], plans: Dict) -> Dict:
    from mall_positioning import second_visit
    from walking_filter import WalkableMap
    minutes, length = sum(t.waypoints[-1, 0] for t in traces) / 60, [float(np.linalg.norm(np.diff(t.waypoints[:, 1:], axis=0), axis=1).sum()) for t in traces]
    area = sum(float(WalkableMap(p).free.sum()) * 0.25 for p in plans.values())
    heard = lambda beacon: float(np.mean([sum(n.startswith("beacon:") == beacon for n in s[1]) for t in traces for s in t.scans if beacon or any(not n.startswith("beacon:") for n in s[1])] or [0]))
    return {"floors": len({t.floor for t in traces}), "walks": len(traces), "days": len({t.day for t in traces}), "phones": dict(Counter(t.phone for t in traces)),
            "walks_per_floor": len(traces) / len({t.floor for t in traces}), "hours": minutes / 60, "waypoints": sum(len(t.waypoints) for t in traces),
            "wifi_scans_per_minute": sum(len(t.wifi) for t in traces) / minutes, "beacons_heard_per_scan": heard(True), "access_points_per_scan": heard(False),
            "walkable_square_metres": area, "metres_walked_per_100_square_metres": 100 * sum(length) / max(area, 1.0),
            "walk_metres": float(np.median(length)), "walk_seconds": float(np.median([t.waypoints[-1, 0] for t in traces])), "second_visit": second_visit(traces)}


# Are the directions right? For several tests and two methods, and from a random surveyed place on the same floor.
# Floors whose plan does not fit the walks have no meaningful routes and are left out.
def test_directions(traces: List[Trace], plans: Dict, site: str, folder: Path, seed: int) -> List[str]:
    from mall_navigation import compare_directions, direction_summary
    tables = {}
    for label in ("new-walk", "new-walk, Wi-Fi every 30 s", "new-walk, beacons only", "first visit again", "later-visit", "later-visit, Wi-Fi every 30 s"):
        for method in ("knn+walk", "knn+walk+magnetic", "hybrid+walk", "hybrid+walk+magnetic"):
            f = folder / "predictions" / f"scores_{label}_{method}.npy"
            if f.exists() and (label == "new-walk" or method.endswith("magnetic")):
                tables[f"{label}_{method}"] = np.load(f)
    if not tables:
        return []
    rng, base = np.random.default_rng(seed), next(iter(tables.values())).copy()
    tested = set(base[:, 0].astype(int))
    for r in base:
        floor = traces[int(r[0])].floor
        others = [t for i, t in enumerate(traces) if t.floor == floor and i not in tested]
        t = others[rng.integers(len(others))]
        r[3:5], r[2] = t.position(rng.uniform(0, t.waypoints[-1, 0])), 1
        r[1] = np.linalg.norm(r[3:5] - traces[int(r[0])].position(r[5]))
    tables["new-walk_random place"] = base
    ignored = json.loads((folder / "choices.json").read_text(encoding="utf-8")).get("walls_ignored", {}).get(f"{site}/new-walk", [])
    rows = compare_directions(traces, {k: p for k, p in plans.items() if k[1] not in ignored}, site, tables, seed=seed)
    if not any(len(r) for r in rows.values()):
        return [f"{site}: directions not tested, the plans name no shops"]
    np.savez_compressed(folder / "directions.npz", **{k: r.astype(np.float32) for k, r in rows.items()})
    save_json(folder / "directions.json", {k: direction_summary(r) for k, r in rows.items() if (r[:, 2] == 1).any()})
    return []


def run(args) -> None:
    import mall_positioning
    from mall_studies import run_studies
    out, source = Path(args.out_dir), args.data
    ensure_dir(out / "cache")
    settings = {**{k: getattr(args, k) for k in ("models", "seed", "split_seed", "epochs")}, "method_version": METHOD_VERSION}
    if (out / "settings.json").exists() and json.loads((out / "settings.json").read_text(encoding="utf-8")) != settings:
        raise SystemExit(f"{out} holds results made with other settings or an earlier version of the method. Choose a new --out-dir.")
    save_json(out / "settings.json", settings)
    malls = take_inventory(source, out, args.jobs)
    tests = {s: possible_tests(v) for s, v in malls.items()}
    # Malls with other phones first, then those visited twice, so that an early stop still answers most.
    order = sorted((s for s in malls if tests[s]["new-walk"]), key=lambda s: (-(tests[s]["new-phone"] > 0), -(tests[s]["later-visit"] > 0), s))
    save_json(out / "skipped.json", sorted(s for s in malls if s not in order))
    order = [s for s in order if not args.sites or s in args.sites]
    members, spent, work = None, 0.0, 0
    for n, site in enumerate(order, 1):
        folder = out / "malls" / site
        if (folder / "done.json").exists():
            print(f"[{n}/{len(order)}] {site}: already finished")
            continue
        t0 = time.time()
        print(f"\n[{n}/{len(order)}] {site}: {len(malls[site])} walks, tests {[s for s in SPLITS if tests[site][s]]}", flush=True)
        ensure_dir(folder)
        try:
            members = members or list_members(source)
            traces, notes = prepare(source, site, members, out / "cache" / f"{site}.pkl", args.jobs)
            _, plans = mall_data.load_cache(out / "cache" / f"{site}.pkl")
            for note in notes:
                print("  note:", note)
            settings_site = ["--cache", str(out / "cache" / f"{site}.pkl"), "--out-dir", str(folder), "--sites", site, "--splits", *SPLITS,
                             "--models", *args.models, "--seed", str(args.seed), "--split-seed", str(args.split_seed), "--jobs", str(args.jobs)]
            settings_site += (["--epochs", str(args.epochs)] if args.epochs else []) + (["--cpu"] if args.cpu else [])
            mall_positioning.run(mall_positioning.build_argparser().parse_args(settings_site))
            # The main results are safe by now, so a problem in an extra test is noted and does not cost the mall.
            for name, extra in (("extra tests", lambda: "knn" in args.models and run_studies(traces, plans, site, folder, args.split_seed, args.jobs)),
                                ("directions", lambda: notes.extend(test_directions(traces, plans, site, folder, args.split_seed)))):
                try:
                    extra()
                except Exception as e:
                    (folder / f"error in {name}.txt").write_text(traceback.format_exc(), encoding="utf-8")
                    notes.append(f"{site}: {name} not finished ({type(e).__name__}: {e})")
            ignored = sorted({f for fs in json.loads((folder / "choices.json").read_text(encoding="utf-8")).get("walls_ignored", {}).values() for f in fs})
            notes += [f"{site}/{f}: the floor plan does not fit the walks, so walls were ignored" for f in ignored]
            save_json(folder / "done.json", {**describe(traces, plans), "notes": notes, "seconds": time.time() - t0})
            (folder / "error.txt").unlink(missing_ok=True)
        except (Exception, SystemExit):
            (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"  FAILED, see {folder / 'error.txt'}", flush=True)
            continue
        finally:
            if not args.keep_cache:
                (out / "cache" / f"{site}.pkl").unlink(missing_ok=True)
        spent, work = spent + time.time() - t0, work + len(malls[site])
        left = sum(len(malls[s]) for s in order[n:] if not (out / "malls" / s / "done.json").exists())
        print(f"  finished in {(time.time() - t0) / 60:.1f} min; about {left * spent / work / 3600:.1f} h left", flush=True)
        try:
            summary(args, quiet=True)
        except Exception:                        # the malls are saved; "summary" can be repeated at any time
            print("  the summary so far could not be made:\n" + traceback.format_exc(), flush=True)
    both_summaries(args)


# ---------------------------------------------------------------- all malls together

# Mean over malls with a 95 % interval from resampling malls.
def across(values: List[float], reps: int = 5000) -> str:
    mean, low, high = interval_over_malls(values, reps)
    return f"{mean:.2f}" if np.isnan(low) else f"{mean:.2f} [{low:.2f}, {high:.2f}]"


def interval_over_malls(values: List[float], reps: int = 5000) -> Tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    if len(v) < 5:
        return float(v.mean()), np.nan, np.nan
    return (float(v.mean()), *np.percentile(np.random.default_rng(0).choice(v, (reps, len(v))).mean(axis=1), [2.5, 97.5]).tolist())


# Mean errors of two score tables on the waypoints that both could score.
def on_shared_waypoints(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    keys = [[(int(r[0]), round(float(r[5]), 3)) for r in t] for t in (a, b)]
    shared = set(keys[0]) & set(keys[1])
    return tuple(float(np.mean([r[1] for r, k in zip(t, ks) if k in shared])) for t, ks in zip((a, b), keys))


LABELS = ["new-walk", "new-walk, Wi-Fi every 30 s", "new-walk, four Wi-Fi scans", "new-walk, beacons only", "first visit again", "later-visit", "later-visit, Wi-Fi every 30 s", "later-visit, beacons only",
          "new-phone", "new-phone, Wi-Fi every 30 s", "new-phone, beacons only"]


def summary(args, quiet: bool = False) -> None:
    out = Path(args.out_dir)
    malls, info, studies, turns, asked, chosen = {}, {}, {}, {}, {}, {}
    read = lambda path: json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for done in sorted((out / "malls").glob("*/done.json")):
        site, folder = done.parent.name, done.parent
        if site in (args.exclude or []):
            continue
        info[site], turns[site], chosen[site], malls[site] = read(done), read(folder / "directions.json"), read(folder / "choices.json"), {}
        for f in (folder / "predictions").glob("scores_*.npy"):
            label, method = f.stem[len("scores_"):].rsplit("_", 1)
            malls[site][label, method] = np.load(f)
        # Without magnetic readings, the filter with the magnetic field is the filter without it.
        for (label, method), r in list(malls[site].items()):
            if method.endswith("+walk") and (label, f"{method}+magnetic") not in malls[site]:
                malls[site][label, f"{method}+magnetic"] = r
                turns[site].setdefault(f"{label}_{method}+magnetic", turns[site].get(f"{label}_{method}")) if f"{label}_{method}" in turns[site] else None
        studies[site] = {name: np.load(folder / "studies" / f) for name, f in read(folder / "studies" / "names.json").items()}
        with open(folder / "summary.csv", newline="", encoding="utf-8") as f:
            asked[site] = {r["split"]: int(r["waypoints_asked"]) for r in csv.DictReader(f)}
    if not malls:
        print("No mall has finished yet")
        return
    methods = [m + s for m in ("knn", "rf", "report", "signal", "hybrid") for s in ("", "+walk", "+walk+magnetic")]
    error = {k: {s: float(m[k][:, 1].mean()) for s, m in malls.items() if k in m} for k in [(a, b) for a in LABELS for b in methods]}
    middle = lambda s, label, method: float(np.median(malls[s][label, method][:, 1])) if (label, method) in malls[s] else None
    known = [m for m in ("hybrid+walk+magnetic", "knn+walk+magnetic", "hybrid+walk", "knn+walk") if error["new-walk", m]]
    best = known[0] if known else next(m for m in reversed(methods) if error["new-walk", m])

    left_out = f" Left out: {', '.join(sorted(args.exclude))}." if args.exclude else ""
    lines = [f"{len(malls)} malls finished. Errors in metres. Each mall counts once, and intervals resample malls.{left_out}", "",
             "| Test | Method | Malls | Walks | Mean error [95% CI] | Median error, typical mall [95% CI] | Best to worst mall | Middle 80% of malls | 75% within, typical | 90% within, typical | Within 5 m | Right floor | Scored |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = []
    for (label, method), by_mall in error.items():
        if not by_mall:
            continue
        parts = [malls[s][label, method] for s in by_mall]
        q = np.array([np.percentile(r[:, 1], [50, 75, 90]) for r in parts])
        rows.append({"test": label, "method": method, "malls": len(parts), "walks": sum(len(np.unique(r[:, 0])) for r in parts), "mean_error": across(list(by_mall.values())),
                     "typical_median": typical(q[:, 0]), "best_median": q[:, 0].min(), "worst_median": q[:, 0].max(), "low_80": np.percentile(q[:, 0], 10), "high_80": np.percentile(q[:, 0], 90),
                     "typical_75": np.median(q[:, 1]), "typical_90": np.median(q[:, 2]), "within_5m": float(np.mean([(r[:, 1] <= 5).mean() for r in parts])),
                     "right_floor": float(np.mean([r[:, 2].mean() for r in parts])), "scored": float(np.mean([len(r) / max(1, asked[s].get(label, 0)) for s, r in zip(by_mall, parts)]))})
        r = rows[-1]
        lines.append(f"| {label} | {method} | {r['malls']} | {r['walks']} | {r['mean_error']} | {r['typical_median']} | {r['best_median']:.2f} to {r['worst_median']:.2f} | {r['low_80']:.2f} to {r['high_80']:.2f} | "
                     f"{r['typical_75']:.2f} | {r['typical_90']:.2f} | {r['within_5m']:.0%} | {r['right_floor']:.1%} | {r['scored']:.0%} |")

    # Differences within the same malls, on the same walks where the test allows it.
    family = best.split("+")[0]
    every, few, alone = LABELS[1:4]
    pairs = [("Steps and floor plan", ("new-walk", f"{family}+walk"), ("new-walk", family))]
    pairs += [(f"Magnetic field: {label}", (label, f"{family}+walk+magnetic"), (label, f"{family}+walk")) for label in LABELS]
    end = best[len(family):]
    pairs += [("Hybrid - k-NN", ("new-walk", "hybrid" + end), ("new-walk", "knn" + end)), ("Hybrid - Transformer", ("new-walk", "hybrid" + end), ("new-walk", "signal" + end)), ("Transformer - k-NN", ("new-walk", "signal" + end), ("new-walk", "knn" + end)),
              ("Hybrid - k-NN, Wi-Fi every 30 s", (every, "hybrid" + end), (every, "knn" + end)), ("Hybrid - k-NN, later visit", ("later-visit", "hybrid" + end), ("later-visit", "knn" + end)),
              ("Transformer - report's, signals alone", ("new-walk", "signal"), ("new-walk", "report"))]
    pairs += [(f"{label} - all Wi-Fi", (label, best), ("new-walk", best)) for label in (every, few, alone)]
    pairs += [("Later visit - first visit again", ("later-visit", best), ("first visit again", best)), ("Later visit, Wi-Fi every 30 s - all Wi-Fi", ("later-visit, Wi-Fi every 30 s", best), ("later-visit", best)),
              ("New phone - usual phone", ("new-phone", best), ("new-walk", best))]
    lines += ["", "| Difference in mean error, same malls | Malls | Metres [95% CI] | Typical mall | Lower in | Wilcoxon p |", "| --- | --- | --- | --- | --- | --- |"]
    changes = []
    for name, a, b in pairs:
        both = [s for s in error.get(a, {}) if s in error.get(b, {})]
        if both and a != b:
            same_walks = a[0].split(",")[0] == b[0].split(",")[0]
            d = [x - y for x, y in (on_shared_waypoints(malls[s][a], malls[s][b]) for s in both)] if same_walks else [error[a][s] - error[b][s] for s in both]
            lines.append(f"| {name} | {len(d)} | {across(d)} | {np.median(d):+.2f} | {sum(x < 0 for x in d)} of {len(d)} malls | {signed_rank(d)} |")
            changes.append((name, d))

    lines += study_lines(studies, changes) + direction_lines(turns, best) + mall_lines(info, malls, best)
    where = lambda c: next(iter(c["gait"])).split("/")[0] + "/new-walk"
    for method in dict.fromkeys((family, "knn")):
        last = [f.get("+walk+magnetic", f["+walk"]) for f in (c[f"{where(c)}/{method}"]["filter"] for c in chosen.values() if f"{where(c)}/{method}" in c)]
        if last:
            lines += ["", f"Chosen on validation walks for {method}: the magnetic field in {sum(bool(s.get('magnetic')) for s in last)} of {len(last)} malls, the walls of the floor plan in {sum(s['walls'] for s in last)}."]
    if chosen:
        lines += ["", f"Walls were ignored on {sum(len(c.get('walls_ignored', {}).get(where(c), [])) for c in chosen.values())} floors because the plan did not fit the walks."]
        gait = np.array([next(iter(c["gait"].values())) for c in chosen.values()])
        lines += [f"Step length {gait[:, 0].min():.2f} to {gait[:, 0].max():.2f} m, typically {np.median(gait[:, 0]):.2f}. Plans turned from north by {np.degrees(np.abs(gait[:, 2])).max():.0f} degrees at most, by more than 10 degrees in {(np.degrees(np.abs(gait[:, 2])) > 10).sum()} malls."]

    # Phones the models had never seen, one line per kind.
    phones = defaultdict(list)
    for site, m in malls.items():
        if ("new-phone", best) in m:
            with open(out / "malls" / site / "walks.csv", newline="", encoding="utf-8") as f:
                phone = {int(r["walk"]): r["phone"] for r in csv.DictReader(f)}
            for r in m["new-phone", best]:
                phones[phone[int(r[0])]].append((site, r[0], r[1], r[2]))
    if phones:
        lines += ["", f"| New phone (sensor names), {best} | Malls | Walks | Median error | Mean error | Right floor |", "| --- | --- | --- | --- | --- | --- |"]
        for name, r in sorted(phones.items(), key=lambda kv: -len(kv[1])):
            e = np.array([x[2] for x in r])
            lines.append(f"| {name} | {len({x[0] for x in r})} | {len({x[:2] for x in r})} | {np.median(e):.2f} | {e.mean():.2f} | {np.mean([x[3] for x in r]):.1%} |")

    # One line per mall.
    columns = [("Floors", "floors", ".0f"), ("Walks", "walks", ".0f"), ("Beacons per scan", "beacons_heard_per_scan", ".1f"), ("Access points per scan", "access_points_per_scan", ".0f"), ("Walkable sq m", "walkable_square_metres", ".0f"),
               ("Metres walked per 100 sq m", "metres_walked_per_100_square_metres", ".0f"), ("Walk, m", "walk_metres", ".0f"), ("Walk, s", "walk_seconds", ".0f")]
    tests = [("new-walk", "New walk"), (every, "Wi-Fi every 30 s"), (few, "Four Wi-Fi scans"), (alone, "Beacons only"), ("first visit again", "First visit again"), ("later-visit", "Later visit"), ("new-phone", "New phone")]
    lines += ["", "| Mall | " + " | ".join(c[0] for c in columns) + " | " + " | ".join(t[1] for t in tests) + " | Right direction |", "| --- |" + " --- |" * (len(columns) + len(tests) + 1)]
    table = []
    for s, v in info.items():
        right = turns[s].get(f"new-walk_{best}", {}).get("right_direction", [None])[0]
        values = [middle(s, label, best) for label, _ in tests]
        lines.append(f"| {s}{' *' if s in DEVELOPMENT else ''} | " + " | ".join(format(v[k], form) for _, k, form in columns) + " | " + " | ".join("-" if e is None else f"{e:.2f}" for e in values) + f" | {'-' if right is None else f'{right:.0%}'} |")
        table.append({"mall": s, **{k: v[k] for _, k, _ in columns}, **{name: e for (_, name), e in zip(tests, values)}, "right_direction": right,
                      **{f"error_{q}": float(np.percentile(malls[s]["new-walk", best][:, 1], q)) for q in range(5, 100, 5)}})
    lines += ["", f"Median error in metres and right directions for {best}. * marks malls used while the method was developed."]
    skipped = read(out / "skipped.json") or []
    lines += [f"Malls with too few walks to test: {', '.join(skipped)}"] if skipped else []
    failed = sorted(p.parent.name for p in (out / "malls").glob("*/error.txt"))
    lines += [f"Failed malls: {', '.join(failed)}"] if failed else []
    lines += ["A new phone usually comes with a different day too, so compare it with the later visit before blaming the phone. Phones are told apart by their sensor names only."]
    stem = "summary_selected" if args.exclude else "summary"
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    changes = [dict(zip(("change", "malls", "metres", "low", "high"), (name, len(d), *interval_over_malls(d)))) for name, d in changes]
    for name, content in ((f"{stem}.csv", rows), (f"{stem}_malls.csv", table), (f"{stem}_changes.csv", changes)):
        if not content:
            continue
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(content[0]))
            w.writeheader()
            w.writerows(content)
    if not quiet:
        print("\n" + "\n".join(lines))


# All malls, and without the ones used for development, unless the malls to leave out were named.
def both_summaries(args) -> None:
    summary(args)
    finished = {f.parent.name for f in (Path(args.out_dir) / "malls").glob("*/done.json")}
    if not args.exclude and finished & set(DEVELOPMENT) and finished - set(DEVELOPMENT):
        summary(argparse.Namespace(**{**vars(args), "exclude": DEVELOPMENT}), quiet=True)


# Median over malls with a 95 % interval from resampling malls.
def typical(values, reps: int = 5000) -> str:
    v = np.asarray(values, dtype=float)
    if len(v) < 5:
        return f"{np.median(v):.2f}"
    low, high = np.percentile(np.median(np.random.default_rng(0).choice(v, (reps, len(v))), axis=1), [2.5, 97.5])
    return f"{np.median(v):.2f} [{low:.2f}, {high:.2f}]"


def signed_rank(d: List[float]) -> str:
    from scipy.stats import wilcoxon
    return f"{wilcoxon(d).pvalue:.1g}" if len(d) >= 6 and any(d) else "-"


# The extra tests of mall_studies.py, each against the full method on the same waypoints. Differences are also added to `changes`.
def study_lines(studies: Dict[str, Dict[str, np.ndarray]], changes: List[Tuple[str, List[float]]] = None) -> List[str]:
    changes = [] if changes is None else changes
    names = list(dict.fromkeys(n for s in studies.values() for n in s))
    if not names:
        return []
    lines = ["", "Extra tests with k-NN, steps, floor plan and magnetic field, on the walks of the new-walk test:", "",
             "| What changes | Malls | Mean error [95% CI] | Median error, typical mall | Difference in mean error [95% CI] | Higher in |", "| --- | --- | --- | --- | --- | --- |"]
    for name in names:
        if name.startswith("other times"):
            continue
        base = "beacons 100 %, Wi-Fi every 30 s" if name.endswith("every 30 s") else "beacons 100 %, all Wi-Fi"
        have = [s for s in studies.values() if name in s and base in s]
        d = [a - b for a, b in (on_shared_waypoints(s[name], s[base]) for s in have)]
        changes += [(name, d)] if name != base else []
        lines.append(f"| {name} | {len(have)} | {across([s[name][:, 1].mean() for s in have])} | {np.median([np.median(s[name][:, 1]) for s in have]):.2f} | "
                     + ("- | - |" if name == base else f"{across(d)} | {sum(x > 0 for x in d)} of {len(d)} |"))
    other = [s for s in studies.values() if "other times: other times" in s]
    if other:
        lines += ["", "Training walks from within 30 minutes of the test walk hidden, against as many training walks from any time. Covered: another training walk passed within 3 m in both cases. "
                  "Walks on floors with fewer than 3 training walks from other times are missing from both rows.", "",
                  "| Points | Malls | Share of points | Other times only: mean error | As many from any time | All training walks | Other times - any time [95% CI] |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for label, choose in (("All", lambda a, b: True), ("Covered", lambda a, b: a <= 3 and b <= 3)):
            found = []
            for s in other:
                tables = [{(int(r[0]), round(float(r[5]), 2)): r for r in s[f"other times: {n}"]} for n in ("other times", "control", "all")]
                shared = sorted(set(tables[0]) & set(tables[1]) & set(tables[2]))
                use = [k for k in shared if choose(tables[0][k][6], tables[1][k][6])]
                if len(use) >= 20:
                    found.append((len(use) / len(s["beacons 100 %, all Wi-Fi"]), *(np.mean([t[k][1] for k in use]) for t in tables)))
            if found:
                f = np.array(found)
                lines.append(f"| {label} | {len(f)} | {f[:, 0].mean():.0%} | {across(f[:, 1])} | {across(f[:, 2])} | {across(f[:, 3])} | {across(f[:, 1] - f[:, 2])} |")
                changes.append((f"no walk from the same half hour, {label.lower()} points", (f[:, 1] - f[:, 2]).tolist()))
    return lines


def direction_lines(turns: Dict[str, Dict], best: str) -> List[str]:
    names = list(dict.fromkeys(n for t in turns.values() for n in t))
    if not names:
        return []
    lines = ["", "| Right direction to a shop, within 45 degrees | Malls | Right floor only [95% CI] | Wrong floors counted as wrong [95% CI] | Opposite direction |", "| --- | --- | --- | --- | --- |"]
    for n in names:
        have = [t[n] for t in turns.values() if n in t]
        percent = lambda key: across([100 * (h[key][0] if isinstance(h[key], (list, tuple)) else h[key]) for h in have])
        lines.append(f"| {n.replace('_', ': ')} | {len(have)} | {percent('right_direction')} | {percent('right_direction_counting_wrong_floors_as_wrong')} | {percent('opposite_direction')} |")
    near = [t[f"new-walk_{best}"]["right_direction_by_error"] for t in turns.values() if f"new-walk_{best}" in t]
    bins = list(dict.fromkeys(k for t in near for k in t))
    if bins:
        lines += ["", "| Position error, new walks | Malls | Right direction [95% CI] |", "| --- | --- | --- |"]
        lines += [f"| {b.replace('position error ', '').replace('10-1000', 'over 10')} | {sum(b in t for t in near)} | {across([100 * t[b] for t in near if b in t])} |" for b in sorted(bins, key=lambda b: int(b.split()[2].split("-")[0]))]
    return lines


# Which properties of a mall go with its error? Rank correlations, with intervals from resampling malls.
def mall_lines(info: Dict[str, Dict], malls: Dict, best: str) -> List[str]:
    from scipy.stats import rankdata, spearmanr
    keys = [("Beacons per scan", "beacons_heard_per_scan"), ("Access points per scan", "access_points_per_scan"), ("Wi-Fi scans per minute", "wifi_scans_per_minute"), ("Walkable area", "walkable_square_metres"),
            ("Metres walked per 100 sq m", "metres_walked_per_100_square_metres"), ("Walks per floor", "walks_per_floor"), ("Floors", "floors")]
    lines, tests = [], [LABELS[0], LABELS[1], "later-visit"]
    cells = {}
    for label in tests:
        use = [s for s in malls if (label, best) in malls[s]]
        if len(use) < 8:
            continue
        y = np.array([np.median(malls[s][label, best][:, 1]) for s in use])
        X = np.array([[info[s][k] for _, k in keys] for s in use], dtype=float)
        rng = np.random.default_rng(0)
        picks = rng.integers(0, len(use), (2000, len(use)))
        for c, (name, _) in enumerate(keys):
            with np.errstate(all="ignore"):
                draws = [np.corrcoef(rankdata(X[p, c]), rankdata(y[p]))[0, 1] for p in picks]
            low, high = np.nanpercentile(draws, [2.5, 97.5])
            cells[name, label] = f"{spearmanr(X[:, c], y).statistic:+.2f} [{low:+.2f}, {high:+.2f}]"
        # Beacons with the other properties held fixed: correlate what is left of the ranks.
        if len(use) >= 20:
            R = np.apply_along_axis(rankdata, 0, np.column_stack([X, y])).astype(float)
            others = np.column_stack([np.ones(len(use)), R[:, 1:len(keys)]])
            left = lambda v: v - others @ np.linalg.lstsq(others, v, rcond=None)[0]
            cells["Beacons per scan, the rest held fixed", label] = f"{np.corrcoef(left(R[:, 0]), left(R[:, -1]))[0, 1]:+.2f}"
    if cells:
        shown = [t for t in tests if any(k[1] == t for k in cells)]
        lines += ["", f"| Rank correlation with a mall's median error [95% CI], {best} | " + " | ".join(shown) + " |", "| --- |" + " --- |" * len(shown)]
        lines += [f"| {n} | " + " | ".join(cells.get((n, t), "-") for t in shown) + " |" for n in dict.fromkeys(k[0] for k in cells)]
    return lines


# ---------------------------------------------------------------- why are some tests worse?

# `apart`: walks kept out of training for another reason, such as the control of the later visit.
def explain_mall(traces: List[Trace], scores: Dict[str, np.ndarray], apart: Dict[str, set] = {}) -> List[Dict]:
    from mall_positioning import build_vocab, set_apart
    path = [t.position(np.arange(0, t.waypoints[-1, 0] + 1, 1.0)) for t in traces]
    rows = []
    for split, r in scores.items():
        tested = set(r[:, 0].astype(int))
        pool = range(len(traces)) if split == "new-walk" else set_apart(traces, "later-visit" if split == "first visit again" else split)[0]
        train = [i for i in pool if i not in tested | apart.get(split, set()) and not traces[i].copy_of]
        known = set(build_vocab(traces, train, 3))
        ground = {f: np.concatenate([path[i] for i in train if traces[i].floor == f]) for f in {traces[i].floor for i in train}}
        truth = np.array([traces[int(x[0])].position(x[5]) for x in r])
        floor = np.array([traces[int(x[0])].floor for x in r])
        away = np.array([np.linalg.norm(ground[f] - p, axis=1).min() for f, p in zip(floor, truth)])
        miss = r[:, 3:5] - truth
        # The share of each walk's strongest signals that training also heard.
        share = lambda i, keep: np.mean([n in known for s in traces[i].wifi for n in keep(s)] or [np.nan])
        strong = [share(i, lambda s: [s[1][k] for k in np.argsort(-s[2])[:20]]) for i in tested if traces[i].wifi]
        beacon = [np.mean([b in known for b in traces[i].beacon_names]) for i in tested if traces[i].beacon_names]
        shift, left = 0.0, r[:, 1].copy()
        for f in np.unique(floor):
            m = floor == f
            if len(np.unique(r[m, 0])) >= 5:                    # a few walks would share a direction by chance
                move = np.median(miss[m], axis=0)
                shift, left[m] = max(shift, float(np.linalg.norm(move))), np.linalg.norm(miss[m] - move, axis=1)
        last = {f: max(date.fromisoformat(traces[i].day) for i in train if traces[i].floor == f) for f in ground}
        gap = [(date.fromisoformat(traces[i].day) - last[traces[i].floor]).days for i in tested]
        near = away <= 3
        rows.append({"split": split, "walks": len(tested), "days_after_last_training_walk": float(np.median(gap)), "median_error": float(np.median(r[:, 1])),
                     "mean_error": float(r[:, 1].mean()), "metres_to_nearest_training_walk": float(np.median(away)), "beyond_5m": float((away > 5).mean()),
                     "mean_error_on_covered_ground": float(r[near, 1].mean()) if near.any() else None, "median_error_on_covered_ground": float(np.median(r[near, 1])) if near.any() else None,
                     "strong_wifi_known": float(np.nanmean(strong)) if strong else None, "beacons_known": float(np.mean(beacon)) if beacon else None,
                     "largest_floor_shift": shift, "median_error_after_shift": float(np.median(left)), "right_floor": float(r[:, 2].mean())})
    return rows


# Does the error grow with the age of the survey, or with the share of access points it still knows?
def age_lines(rows: List[Dict]) -> List[str]:
    from scipy.stats import rankdata, spearmanr
    find = lambda split: {r["mall"]: r for r in rows if r["split"] == split}
    before, later = find("first visit again"), find("later-visit")
    both = [m for m in later if m in before]
    if len(both) < 8:
        return []
    rise = np.array([later[m]["median_error"] - before[m]["median_error"] for m in both])
    lines = ["", "| Rise of the median error on the later visit against | Malls | Rank correlation [95% CI] | p |", "| --- | --- | --- | --- |"]
    picks = np.random.default_rng(0).integers(0, len(both), (3000, len(both)))
    for name, key in (("days since the survey", "days_after_last_training_walk"), ("strong Wi-Fi still known", "strong_wifi_known"), ("beacons still known", "beacons_known"), ("points beyond 5 m from the survey", "beyond_5m")):
        x = np.array([np.nan if later[m][key] is None else later[m][key] for m in both], dtype=float)
        if np.isnan(x).any() or len(set(x)) < 3:
            continue
        with np.errstate(all="ignore"):
            draws = [np.corrcoef(rankdata(x[p]), rankdata(rise[p]))[0, 1] for p in picks]
        low, high = np.nanpercentile(draws, [2.5, 97.5])
        result = spearmanr(x, rise)
        lines.append(f"| {name} | {len(both)} | {result.statistic:+.2f} [{low:+.2f}, {high:+.2f}] | {result.pvalue:.1g} |")
    days = np.array([later[m]["days_after_last_training_walk"] for m in both])
    for name, on in (("within 60 days", days < 60), ("after 60 days or more", days >= 60)):
        if on.any():
            lines.append(f"\nMedian rise {name}: {np.median(rise[on]):+.2f} m ({on.sum()} malls).")
    return lines


def explain(args) -> None:
    out, members = Path(args.out_dir), list_members(args.data)
    rows = []
    for done in sorted((out / "malls").glob("*/done.json")):
        site, folder = done.parent.name, done.parent
        files = {split: folder / "predictions" / f"scores_{split}_{args.method}.npy" for split in ("new-walk", "first visit again", "later-visit", "new-phone")}
        if site in (args.exclude or []) or not (files["later-visit"].exists() or files["new-phone"].exists()):
            continue
        cache = out / "cache" / f"{site}.pkl"
        if cache.exists():
            traces, _ = mall_data.load_cache(cache)
        else:
            traces, _ = prepare(args.data, site, members, cache, args.jobs)
            cache.unlink(missing_ok=True)
        with open(folder / "walks.csv", newline="", encoding="utf-8") as f:
            if [r["name"] for r in csv.DictReader(f)] != [t.name for t in traces]:
                raise SystemExit(f"{site}: the walks differ from the ones behind the results")
        apart = {"later-visit": set(np.load(files["first visit again"])[:, 0].astype(int))} if files["first visit again"].exists() else {}
        rows += [{"mall": site, **r} for r in explain_mall(traces, {s: np.load(p) for s, p in files.items() if p.exists()}, apart)]
        print(f"{site} done", flush=True)
    if not rows:
        print("No finished mall has a later visit or another phone")
        return
    with open(out / "explain.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    show = lambda v, form: "-" if v is None else format(v, form)
    lines = ["| Mall | Test | Walks | Days after training | Median error | On covered ground | After removing a floor shift | Largest shift | To nearest training walk | Beyond 5 m | Strong Wi-Fi known | Beacons known | Right floor |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['mall']} | {r['split']} | {r['walks']} | {r['days_after_last_training_walk']:.0f} | {r['median_error']:.2f} | "
                     f"{show(r['median_error_on_covered_ground'], '.2f')} | {r['median_error_after_shift']:.2f} | {r['largest_floor_shift']:.1f} | {r['metres_to_nearest_training_walk']:.1f} | {r['beyond_5m']:.0%} | "
                     f"{show(r['strong_wifi_known'], '.0%')} | {show(r['beacons_known'], '.0%')} | {r['right_floor']:.0%} |")
    lines += ["", "| Extra mean error, same malls | Malls | All points [95% CI] | Covered ground only [95% CI] |", "| --- | --- | --- | --- |"]
    for label, split, against in (("Later visit, against the first visit again", "later-visit", "first visit again"), ("Other phone, against new walks", "new-phone", "new-walk")):
        base = {r["mall"]: r for r in rows if r["split"] == against}
        chosen = [r for r in rows if r["split"] == split and r["mall"] in base]
        if chosen:
            extra = lambda key: across([r[key] - base[r["mall"]][key] for r in chosen if r[key] is not None and base[r["mall"]][key] is not None])
            lines.append(f"| {label} | {len(chosen)} | {extra('mean_error')} | {extra('mean_error_on_covered_ground')} |")
    lines += age_lines(rows)
    lines += ["", f"Method: {args.method}. Covered ground is within 3 m of a training walk. A floor shift is the median error vector of a floor with at least five test walks; "
              "removing it helps only if all errors on a floor point the same way. Strong Wi-Fi is the 20 strongest signals of each scan; known means heard in at least three training walks."]
    (out / "explain.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def main(argv: Iterable[str] = None) -> None:
    p = argparse.ArgumentParser(description="Test the mall positioning models across the MLoc malls")
    sub = p.add_subparsers(dest="command", required=True)
    for name, func in (("inventory", inventory), ("run", run), ("summary", both_summaries), ("explain", explain)):
        c = sub.add_parser(name)
        c.add_argument("--out-dir", required=True)
        if name != "summary":
            c.add_argument("--data", required=True, help="The downloaded .zip, or a folder with the unpacked files")
            c.add_argument("--jobs", type=int, default=4, help="Processes that read recordings")
        if name != "inventory":
            c.add_argument("--exclude", nargs="+", help="Leave these malls out of the combined tables")
        if name == "explain":
            c.add_argument("--method", default="hybrid+walk+magnetic")
        if name == "run":
            c.add_argument("--models", nargs="+", default=["knn", "signal", "hybrid"])
            c.add_argument("--sites", nargs="+", help="Only these malls")
            c.add_argument("--seed", type=int, default=0)
            c.add_argument("--split-seed", type=int, default=1, help="Which walks are held out. 0 was used while the method was developed")
            c.add_argument("--epochs", type=int, default=None, help="For smoke tests only")
            c.add_argument("--keep-cache", action="store_true", help="Keep the compact copy of each mall")
            c.add_argument("--cpu", action="store_true")
        c.set_defaults(func=func)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

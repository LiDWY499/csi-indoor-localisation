from __future__ import annotations

# Test the mall positioning models across many malls, with the full MLoc dataset (Hu et al., "Experience:
# Practical Indoor Localization for Malls", MobiCom 2022; https://github.com/kumius/MLoc).
#
#   inventory   list malls, floors, visits and phones. Reads only the start of each recording.
#   run         train and test on each mall in turn. Finished malls are kept, so it can be stopped and repeated.
#   summary     combine the malls. "run" also does this after every mall.
#
# --data is the downloaded .zip, read without unpacking it, or a folder that holds the unpacked files.
#
# - A model is trained and tested within one mall, because malls share no signals.
# - Uncertainty is measured across malls, not walks: the question is how well this works in the next mall.
# - Malls with fewer than 20 walks, and floors with fewer than 5, are left out and listed.
import argparse
import csv
import io
import json
import os
import pickle
import re
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

import mall_data
from csi_common import ensure_dir, save_json
from mall_data import FloorPlan, Trace, mark_copies, parse_floor_plan, parse_trace, phone_of

MIN_WALKS, MIN_FLOOR_WALKS = 20, 5
EARLIEST = 1420070400            # 1 January 2015; an earlier clock is wrong and would look like another visit
SPLITS = ["new-walk", "later-visit", "new-phone"]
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
    with open_text(source, member) as f:
        for line in f:
            if line[0] == "#":
                header.append(line)
            elif "TYPE_WAYPOINT" in line:
                first = int(line.split("\t")[0])
                break
            elif len(header) > 200:
                break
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
        walks = list_walks(list_members(source))
        with Pool(jobs) as pool:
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
    with Pool(jobs) as pool:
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
    ensure_dir(cache.parent)
    with open(cache, "wb") as f:
        pickle.dump((kept, plans), f)
    return kept, notes


def describe(traces: List[Trace]) -> Dict:
    from mall_positioning import second_visit
    minutes = sum(t.waypoints[-1, 0] for t in traces) / 60
    return {"floors": len({t.floor for t in traces}), "walks": len(traces), "days": len({t.day for t in traces}), "phones": dict(Counter(t.phone for t in traces)),
            "walks_per_floor": len(traces) / len({t.floor for t in traces}), "hours": minutes / 60,
            "wifi_scans_per_minute": sum(len(t.wifi) for t in traces) / minutes,
            "beacons_heard_per_scan": float(np.mean([sum(n.startswith("beacon:") for n in s[1]) for t in traces for s in t.scans] or [0])),
            "second_visit": second_visit(traces)}


def run(args) -> None:
    import mall_navigation
    import mall_positioning
    out, source = Path(args.out_dir), args.data
    ensure_dir(out / "cache")
    settings = {k: getattr(args, k) for k in ("models", "seed", "epochs")}
    if (out / "settings.json").exists() and json.loads((out / "settings.json").read_text(encoding="utf-8")) != settings:
        raise SystemExit(f"{out} holds results made with other settings. Choose a new --out-dir.")
    save_json(out / "settings.json", settings)
    malls = take_inventory(source, out, args.jobs)
    tests = {s: possible_tests(v) for s, v in malls.items()}
    # Malls with other phones first, then those visited twice, so that an early stop still answers most.
    order = sorted((s for s in malls if tests[s]["new-walk"]), key=lambda s: (-(tests[s]["new-phone"] > 0), -(tests[s]["later-visit"] > 0), s))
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
            for note in notes:
                print("  note:", note)
            settings_site = ["--cache", str(out / "cache" / f"{site}.pkl"), "--out-dir", str(folder), "--sites", site, "--splits", *SPLITS,
                             "--models", *args.models, "--seed", str(args.seed), "--jobs", str(args.jobs)]
            settings_site += (["--epochs", str(args.epochs)] if args.epochs else []) + (["--cpu"] if args.cpu else [])
            mall_positioning.run(mall_positioning.build_argparser().parse_args(settings_site))
            if "hybrid" in args.models:
                try:
                    mall_navigation.evaluate(argparse.Namespace(cache=str(out / "cache" / f"{site}.pkl"), results=str(folder), split="new-walk",
                                                                method="hybrid+walk", sites=[site], shops=5))
                except Exception as e:           # for example, a plan without shop names
                    notes.append(f"{site}: directions not tested ({type(e).__name__}: {e})")
            save_json(folder / "done.json", {**describe(traces), "notes": notes, "seconds": time.time() - t0})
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
        summary(args, quiet=True)
    summary(args)


# ---------------------------------------------------------------- all malls together

# Mean over malls with a 95 % interval from resampling malls.
def across(values: List[float], reps: int = 5000) -> str:
    v = np.asarray(values, dtype=float)
    if len(v) < 5:
        return f"{v.mean():.2f}"
    low, high = np.percentile(np.random.default_rng(0).choice(v, (reps, len(v))).mean(axis=1), [2.5, 97.5])
    return f"{v.mean():.2f} [{low:.2f}, {high:.2f}]"


def summary(args, quiet: bool = False) -> None:
    out = Path(args.out_dir)
    malls, info = {}, {}
    for done in sorted((out / "malls").glob("*/done.json")):
        site = done.parent.name
        info[site] = json.loads(done.read_text(encoding="utf-8"))
        malls[site] = {}
        for f in (done.parent / "predictions").glob("scores_*.npy"):
            label, method = f.stem[len("scores_"):].rsplit("_", 1)
            malls[site][label, method] = np.load(f)
    if not malls:
        print("No mall has finished yet")
        return
    labels = ["new-walk", "new-walk, limited Wi-Fi", "the same, beacons ignored", "later-visit", "new-phone"]
    methods = [m + s for m in ("knn", "rf", "report", "signal", "hybrid") for s in ("", "+walk")]
    error = {k: {s: float(m[k][:, 1].mean()) for s, m in malls.items() if k in m} for k in [(a, b) for a in labels for b in methods]}

    lines = [f"{len(malls)} malls finished. Errors in metres. Each mall counts once, and intervals resample malls.", "",
             "| Test | Method | Malls | Walks | Mean error [95% CI] | Median error, typical mall | Best to worst mall | Within 5 m | Right floor |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = []
    for (label, method), by_mall in error.items():
        if not by_mall:
            continue
        parts = [malls[s][label, method] for s in by_mall]
        medians = [float(np.median(r[:, 1])) for r in parts]
        rows.append({"test": label, "method": method, "malls": len(parts), "walks": sum(len(np.unique(r[:, 0])) for r in parts), "mean_error": across(list(by_mall.values())),
                     "median_of_medians": float(np.median(medians)), "best_median": min(medians), "worst_median": max(medians),
                     "within_5m": float(np.mean([(r[:, 1] <= 5).mean() for r in parts])), "right_floor": float(np.mean([r[:, 2].mean() for r in parts]))})
        r = rows[-1]
        lines.append(f"| {label} | {method} | {r['malls']} | {r['walks']} | {r['mean_error']} | {r['median_of_medians']:.2f} | {r['best_median']:.2f} to {r['worst_median']:.2f} | {r['within_5m']:.0%} | {r['right_floor']:.1%} |")

    # Differences within the same malls.
    pairs = [("Step tracking", ("new-walk", "hybrid+walk"), ("new-walk", "hybrid")), ("Hybrid - k-NN", ("new-walk", "hybrid+walk"), ("new-walk", "knn+walk")),
             ("New Transformer - report's", ("new-walk", "signal"), ("new-walk", "report")), ("New Transformer - k-NN", ("new-walk", "signal"), ("new-walk", "knn")),
             ("Limited Wi-Fi: beacons used - ignored", ("new-walk, limited Wi-Fi", "hybrid+walk"), ("the same, beacons ignored", "hybrid+walk")),
             ("Limited Wi-Fi - all Wi-Fi", ("new-walk, limited Wi-Fi", "hybrid+walk"), ("new-walk", "hybrid+walk")),
             ("Later visit - same days", ("later-visit", "hybrid+walk"), ("new-walk", "hybrid+walk")), ("New phone - usual phones", ("new-phone", "hybrid+walk"), ("new-walk", "hybrid+walk"))]
    lines += ["", "| Difference in mean error, same malls | Malls | Metres [95% CI] | Lower in |", "| --- | --- | --- | --- |"]
    for name, a, b in pairs:
        both = [s for s in error[a] if s in error[b]]
        if both:
            d = [error[a][s] - error[b][s] for s in both]
            lines.append(f"| {name} | {len(d)} | {across(d)} | {sum(x < 0 for x in d)} of {len(d)} malls |")

    # Phones the models had never seen, one line per kind.
    phones = defaultdict(list)
    for site, m in malls.items():
        if ("new-phone", "hybrid+walk") in m:
            with open(out / "malls" / site / "walks.csv", newline="", encoding="utf-8") as f:
                phone = {int(r["walk"]): r["phone"] for r in csv.DictReader(f)}
            for r in m["new-phone", "hybrid+walk"]:
                phones[phone[int(r[0])]].append((site, r[0], r[1], r[2]))
    if phones:
        lines += ["", "| New phone (sensor names), hybrid+walk | Malls | Walks | Median error | Mean error | Right floor |", "| --- | --- | --- | --- | --- | --- |"]
        for name, r in sorted(phones.items(), key=lambda kv: -len(kv[1])):
            e = np.array([x[2] for x in r])
            lines.append(f"| {name} | {len({x[0] for x in r})} | {len({x[:2] for x in r})} | {np.median(e):.2f} | {e.mean():.2f} | {np.mean([x[3] for x in r]):.1%} |")

    median = lambda s, label: f"{np.median(malls[s][label, 'hybrid+walk'][:, 1]):.2f}" if (label, "hybrid+walk") in malls[s] else "-"
    lines += ["", "| Mall | Floors | Walks per floor | Beacons per scan | Wi-Fi scans per minute | New walk | Limited Wi-Fi | Beacons ignored | Later visit | New phone | Right direction |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    turns = []
    for s, i in info.items():
        nav = out / "malls" / s / "navigation_new-walk_hybrid+walk.json"
        right = json.loads(nav.read_text(encoding="utf-8"))["right_direction"][0] if nav.exists() else None
        turns += [right] if right is not None else []
        lines.append(f"| {s} | {i['floors']} | {i['walks_per_floor']:.0f} | {i['beacons_heard_per_scan']:.1f} | {i['wifi_scans_per_minute']:.0f} | "
                     + " | ".join(median(s, label) for label in labels) + f" | {'-' if right is None else f'{right:.0%}'} |")
    lines += ["", "Median error in metres for hybrid+walk in each mall."]
    if turns:
        lines.append(f"Right direction to a shop, new walks: {across([100 * t for t in turns])} percent over {len(turns)} malls.")
    failed = sorted(p.parent.name for p in (out / "malls").glob("*/error.txt"))
    lines += [f"Failed malls: {', '.join(failed)}"] if failed else []
    lines += ["A new phone usually comes with a different day too, so compare it with the later visit before blaming the phone.",
              "Phones are told apart by their sensor names only."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if not quiet:
        print("\n" + "\n".join(lines))


def main(argv: Iterable[str] = None) -> None:
    p = argparse.ArgumentParser(description="Test the mall positioning models across the MLoc malls")
    sub = p.add_subparsers(dest="command", required=True)
    for name, func in (("inventory", inventory), ("run", run), ("summary", summary)):
        c = sub.add_parser(name)
        c.add_argument("--out-dir", required=True)
        if name != "summary":
            c.add_argument("--data", required=True, help="The downloaded .zip, or a folder with the unpacked files")
            c.add_argument("--jobs", type=int, default=4, help="Processes that read recordings")
        if name == "run":
            c.add_argument("--models", nargs="+", default=["knn", "report", "signal", "hybrid"])
            c.add_argument("--sites", nargs="+", help="Only these malls")
            c.add_argument("--seed", type=int, default=0)
            c.add_argument("--epochs", type=int, default=None, help="For smoke tests only")
            c.add_argument("--keep-cache", action="store_true", help="Keep the compact copy of each mall")
            c.add_argument("--cpu", action="store_true")
        c.set_defaults(func=func)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

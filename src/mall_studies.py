from __future__ import annotations

# What does the accuracy in a mall depend on? Extra tests on the same held-out walks, with one method that is
# quick to fit: k-NN with steps, the floor plan and the magnetic field.
#
#   other times     Hide every training walk recorded within 30 minutes of the test walk. Surveyors cover a floor in
#                   one or two sessions, so most test walks have a training walk about a minute away. The control
#                   trains on as many walks, picked at random from all of them.
#   beacons         Hide a share of the mall's beacons, or all of them. Comparing malls with many and few beacons
#                   cannot show the cause; removing beacons from the same mall can.
#   survey          Train on a half or a quarter of the walks.
#   without plan    Ignore the walls of the floor plan.
#   first fix       Position the first scan only and count steps from there, without and with the magnetic field.
#   floor centre    Always answer the middle of the surveyed area, on the true floor.
#
# Each test saves one row for each waypoint: walk, error, right floor?, estimate, time, and metres to the nearest
# training walk that was not hidden. `summary` in mloc_benchmark.py combines the malls.
import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial import cKDTree

import mall_positioning as mp
from csi_common import ensure_dir, save_json
from mall_data import Trace

SESSION = 30 * 60.0            # seconds
METHOD = "knn+walk+magnetic"


def slim(t: Trace) -> Trace:       # what the filter and the magnetic map need
    return replace(t, wifi=[], scans=[], beacons=None)


# Metres from each waypoint of a walk to the nearest place where one of `ids` walked on that floor.
def distance_to_survey(t: Trace, traces: List[Trace], ids: List[int]) -> np.ndarray:
    path = [traces[i].position(np.arange(0, traces[i].waypoints[-1, 0] + 1, 1.0)) for i in ids if traces[i].floor == t.floor]
    return cKDTree(np.concatenate(path)).query(t.waypoints[:, 1:])[0] if path else np.full(len(t.waypoints), np.inf)


class Study:
    """One mall, its split and the settings chosen in the main test."""

    def __init__(self, traces, plans, site: str, seed: int, choices: Dict, jobs: int = -1, min_walks: int = 3):
        self.traces, self.site, self.jobs, self.min_walks, self.seed = traces, site, jobs, min_walks, seed
        self.train, self.val, self.test = mp.split_walks(traces, "new-walk", seed)
        self.floors = sorted({t.floor for t in traces})
        self.maps = {f: mp.WalkableMap(plans[site, f]) for f in self.floors}
        for f in choices.get("walls_ignored", {}).get(site, []):
            self.maps[f].free[:] = True
        chosen = choices[f"{site}/new-walk/knn"]
        self.k, self.setting = chosen["k"], chosen["filter"].get("+walk+magnetic", chosen["filter"]["+walk"])
        self.vocab = mp.build_vocab(traces, self.train, min_walks)
        self.gait, self.magnetic = mp.learn_gait(traces, self.train), mp.MagneticMap(traces, self.train)
        self.full = self.scans(self.train, (None, 0), marked_only=True)
        self.predict = mp.fit_knn(self.full, self.full, len(self.floors), 0, None, ks=self.k)[0]

    def scans(self, ids, views=(None,), vocab=None, marked_only: bool = False):
        return mp.Scans(self.traces, ids, vocab or self.vocab, self.floors, views=views, marked_only=marked_only)

    def usual(self, predict, vocab=None) -> List[float]:
        a, b = self.scans(self.val, vocab=vocab), self.scans(self.val, (mp.LIMIT,), vocab)
        pa, pb = predict(a), predict(b)
        return mp.usual_errors((a, pa), (b, pb), (b, pb))

    # Fit k-NN on some walks and signal sources, choose how far to trust it, and score the test walks.
    def refit(self, ids: List[int], vocab: Dict[str, int], views: Dict[str, object], sensors_too: bool = False) -> Dict[str, np.ndarray]:
        train = self.scans(ids, (None, 0), vocab, marked_only=True)
        checks = [s for s in (self.scans(self.val, (v,), vocab) for v in (None, mp.LIMIT)) if len(s)]
        if len(train) < 50 or not checks:
            return {}
        predict, _ = mp.fit_knn(train, self.scans(self.val, (None, 0), vocab, marked_only=True), len(self.floors), 0, None)
        gait, magnetic = (mp.learn_gait(self.traces, ids), mp.MagneticMap(self.traces, ids)) if sensors_too else (self.gait, self.magnetic)
        typical, rest = self.usual(predict, vocab), (self.maps, self.floors, gait, 0, magnetic)
        options = [{**self.setting, "trust": a} for a in (0.15, 0.4, 1.0)]
        cases = [mp.walk_by_walk(self.traces, self.val, s, predict(s), typical) for s in checks]
        setting = options[int(np.argmin(mp.compare_settings(cases, options, self.jobs, *rest)))]
        out = {}
        for name, view in views.items():
            test = self.scans(self.test, (view,), vocab)
            if len(test):
                out[name] = mp.score_walks(self.traces, self.test, test, predict(test), typical, self.maps, self.floors, setting, gait, magnetic=magnetic)
        return out

    def with_beacons(self, share: float) -> Dict[str, int]:
        beacons = sorted(a for a in self.vocab if a.startswith("beacon:"))
        kept = set(np.random.default_rng(0).permutation(beacons)[:round(share * len(beacons))])
        return {a: k for k, a in enumerate(a for a in sorted(self.vocab) if not a.startswith("beacon:") or a in kept)}

    # Training walks close in time to walk i, on any floor.
    def same_session(self, i: int) -> np.ndarray:
        t = self.traces
        a, b = t[i].start, t[i].start + t[i].waypoints[-1, 0]
        return np.array([t[j].start + t[j].waypoints[-1, 0] > a - SESSION and t[j].start < b + SESSION for j in self.train])

    def other_times(self) -> Dict[str, np.ndarray]:
        train, typical, tasks = np.array(self.train), self.usual(self.predict), []
        test = self.scans(self.test)
        for i in self.test:
            rng, near, floor = np.random.default_rng([self.seed, i]), self.same_session(i), np.array([self.traces[j].floor == self.traces[i].floor for j in train])
            mine = np.flatnonzero(test.walk == i)
            if not near.any() or (~near & floor).sum() < 3 or not len(mine):      # nothing to hide, or nothing left on this floor
                continue
            # As many walks as remain, on every floor, whenever they were recorded.
            control = np.zeros(len(train), dtype=bool)
            for f in self.floors:
                on = np.flatnonzero([self.traces[j].floor == f for j in train])
                control[rng.permutation(on)[:(~near[on]).sum()]] = True
            for name, keep in (("other times", ~near), ("control", control), ("all", np.ones(len(train), dtype=bool))):
                part = test.only(test.walk == i)
                xy, _, prob = self.predict(part, ~np.isin(self.full.walk, train[keep]))
                here = [int(j) for j in train[keep & floor]]
                tasks.append((name, i, (part.time, xy, np.asarray(typical)[part.kind], prob, part.no_wifi), here))
        light = {j: slim(self.traces[j]) for j in [*self.train, *self.test]}
        rows = Parallel(n_jobs=self.jobs)(delayed(one_walk)(i, light[i], signals, [light[j] for j in here], self.maps, self.floors, self.setting, self.gait) for _, i, signals, here in tasks)
        return {f"other times: {name}": np.concatenate([r for (n, *_), r in zip(tasks, rows) if n == name]) for name in ("other times", "control", "all")} if tasks else {}

    def baselines(self) -> Dict[str, np.ndarray]:
        test, typical = self.scans(self.test), self.usual(self.predict)
        first = np.r_[True, test.walk[1:] != test.walk[:-1]]
        # The first scan with Wi-Fi, or the first of all.
        for a in np.flatnonzero(first):
            mine = np.flatnonzero(test.walk == test.walk[a])
            wifi = mine[~test.no_wifi[mine]]
            first[mine] = False
            first[wifi[0] if len(wifi) else a] = True
        start = test.only(first)
        score = lambda setting: mp.score_walks(self.traces, self.test, start, self.predict(start), typical, self.maps, self.floors, setting, self.gait, magnetic=self.magnetic)
        out = {"first fix, then steps": score({**self.setting, "magnetic": 0}), "first fix, then steps and magnetic field": score({**self.setting, "magnetic": self.setting.get("magnetic") or 0.1})}
        middle = {f: np.concatenate([self.traces[i].position(np.arange(0, self.traces[i].waypoints[-1, 0] + 1, 1.0)) for i in self.train if self.traces[i].floor == f] or [np.zeros((1, 2))]).mean(axis=0) for f in self.floors}
        rows = []
        for i in self.test:
            t = self.traces[i]
            w, m = t.waypoints, middle[t.floor]
            rows.append(np.column_stack([np.full(len(w), i), np.linalg.norm(w[:, 1:] - m, axis=1), np.ones(len(w)), np.tile(m, (len(w), 1)), w[:, 0]]))
        out["floor centre"] = np.concatenate(rows)
        return out

    def without_plan(self) -> np.ndarray:
        typical = self.usual(self.predict)
        cases = [mp.walk_by_walk(self.traces, self.val, s, self.predict(s), typical) for s in (self.scans(self.val), self.scans(self.val, (mp.LIMIT,)))]
        options = [{**s, "magnetic": self.setting.get("magnetic", 0)} for s in mp.SETTINGS if not s["walls"]]
        setting = options[int(np.argmin(mp.compare_settings(cases, options, self.jobs, self.maps, self.floors, self.gait, 0, self.magnetic)))]
        test = self.scans(self.test)
        return mp.score_walks(self.traces, self.test, test, self.predict(test), typical, self.maps, self.floors, setting, self.gait, magnetic=self.magnetic)

    def run(self) -> Dict[str, np.ndarray]:
        out, every, slow = {}, None, mp.GAP
        for name, view in (("all Wi-Fi", every), ("Wi-Fi every 30 s", slow)):
            test = self.scans(self.test, (view,))
            out[f"beacons 100 %, {name}"] = mp.score_walks(self.traces, self.test, test, self.predict(test), self.usual(self.predict), self.maps, self.floors, self.setting, self.gait, magnetic=self.magnetic)
        if any(a.startswith("beacon:") for a in self.vocab):
            for share in (0.5, 0.25, 0.0):
                for name, r in self.refit(self.train, self.with_beacons(share), {"all Wi-Fi": every, "Wi-Fi every 30 s": slow}).items():
                    out[f"beacons {share:.0%}, {name}".replace("%", " %")] = r
        order = np.random.default_rng([self.seed, 1]).permutation(self.train)
        for share in (0.5, 0.25):
            some = []
            for f in self.floors:                  # the same share of every floor
                on = [int(i) for i in order if self.traces[i].floor == f]
                some += on[:max(1, round(share * len(on)))]
            vocab = mp.build_vocab(self.traces, some, self.min_walks)
            for _, r in (self.refit(sorted(some), vocab, {"all Wi-Fi": every}, sensors_too=True) if vocab else {}).items():
                out[f"survey {share:.0%}".replace("%", " %")] = r
        return {**out, "without plan": self.without_plan(), **self.baselines(), **self.other_times()}


# Score one walk with a magnetic map made from the given training walks, and add the distance to the nearest of them.
def one_walk(i: int, t: Trace, signals, training: List[Trace], maps, floors, setting, gait) -> np.ndarray:
    magnetic = mp.MagneticMap(training, list(range(len(training))))
    r = mp.score_walk(i, t, signals, maps, floors, setting, gait, 0, magnetic)
    away = distance_to_survey(t, training, list(range(len(training))))
    return np.column_stack([r, np.interp(r[:, 5], t.waypoints[:, 0], away)])


def run_studies(traces: List[Trace], plans: Dict, site: str, results: Path, seed: int, jobs: int = -1) -> Dict[str, np.ndarray]:
    choices = json.loads((Path(results) / "choices.json").read_text(encoding="utf-8"))
    study = Study(copy.copy(traces), plans, site, seed, choices, jobs)
    tables = study.run()
    ensure_dir(Path(results) / "studies")
    names = {}
    for n, (name, r) in enumerate(tables.items()):
        names[name] = f"{n:02d}.npy"
        np.save(Path(results) / "studies" / names[name], r)
        print(f"  {name:<44} median {np.median(r[:, 1]):5.2f} m  mean {r[:, 1].mean():5.2f}  n={len(r)}", flush=True)
    save_json(Path(results) / "studies" / "names.json", names)
    return tables

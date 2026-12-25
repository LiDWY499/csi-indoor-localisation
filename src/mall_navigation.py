from __future__ import annotations

# Find a shop, plan a walking route to it (across floors if needed) and give directions.
#
#   route     print directions from a position to a shop
#   evaluate  how often is the direction right when the start comes from the positioning model?
#   demo      write demo/mall.json, the data behind demo/index.html (replays of walks the models never saw)
#
# Shops are matched by the names on the floor plan. The plans do not mark doors, so a route ends at the
# nearest walkable spot beside the shop. Changing floors uses lifts and escalators that appear on both
# floors at the same place.
import argparse
import html
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from csi_common import ensure_dir
from mall_data import FloorPlan, load_mall

CONNECTORS = {"dianti": "lift", "zidongfuti": "escalator"}       # names used on the floor plans
FLOOR_CHANGE = 25.0                                              # metres of walking that one change is worth


class FloorGraph:
    """Walkable half-metre cells joined to their neighbours. Cells near walls cost more, so routes keep to the middle."""

    def __init__(self, plan: FloorPlan):
        from mall_positioning import WalkableMap
        area = WalkableMap(plan)
        self.plan, self.cell = plan, area.cell
        parts, _ = label(area.free, structure=np.ones((3, 3)))
        self.free = parts == np.bincount(parts[parts > 0]).argmax()      # the main connected area
        self.index = np.full(self.free.shape, -1)
        self.index[self.free] = np.arange(self.free.sum())
        self.points = (np.argwhere(self.free) + 0.5) * self.cell
        clear = distance_transform_edt(self.free) * self.cell
        cost = 1 + 2 * np.exp(-clear / 0.8)
        rows, cols, weights = [], [], []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            a = (slice(0, -dx or None), slice(max(0, -dy), -dy if dy > 0 else None))
            b = (slice(dx, None), slice(max(0, dy), dy if dy < 0 else None))
            both = self.free[a] & self.free[b]
            rows.append(self.index[a][both])
            cols.append(self.index[b][both])
            weights.append(np.hypot(dx, dy) * self.cell * (cost[a][both] + cost[b][both]) / 2)
        n = len(self.points)
        self.graph = csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

    def nearest(self, xy) -> int:
        return int(np.linalg.norm(self.points - np.asarray(xy, dtype=float), axis=1).argmin())

    # Walkable cells beside a shop.
    def beside(self, rings: List[np.ndarray]) -> np.ndarray:
        edge = np.concatenate([r[:-1] + (r[1:] - r[:-1]) * t for r in rings for t in np.linspace(0, 1, 8)])
        d = np.min([np.linalg.norm(self.points - e, axis=1) for e in edge], axis=0)
        return np.flatnonzero(d <= max(d.min() + 0.3, 1.0))

    # Cost to reach any of `targets` from everywhere, and the next cell on the way.
    def distances(self, targets) -> Tuple[np.ndarray, np.ndarray]:
        cost, before, _ = dijkstra(self.graph, directed=False, indices=np.atleast_1d(targets), min_only=True, return_predecessors=True)
        return cost, before

    def path(self, start: int, before: np.ndarray) -> np.ndarray:
        cells = [start]
        while before[cells[-1]] >= 0:
            cells.append(before[cells[-1]])
        return self.points[cells]


class Mall:
    def __init__(self, plans: Dict[Tuple[str, str], FloorPlan], site: str):
        self.floors = {f: FloorGraph(p) for (s, f), p in plans.items() if s == site}
        self.shops: Dict[str, List[Tuple[str, List[np.ndarray]]]] = {}
        self.connectors: Dict[str, List[Tuple[str, np.ndarray]]] = {}
        for f, g in self.floors.items():
            for name, rings in g.plan.units:
                name = html.unescape(name).strip()
                if name in CONNECTORS:
                    self.connectors.setdefault(f, []).append((name, np.mean(rings[0], axis=0)))
                elif name:
                    self.shops.setdefault(name, []).append((f, rings))

    def find(self, text: str) -> str:
        plain = lambda s: "".join(c for c in s.lower() if c.isalnum())
        hits = sorted((n for n in self.shops if plain(text) in plain(n)), key=len)
        if not hits:
            raise KeyError(f"No shop matching '{text}'")
        return hits[0]

    # A list of (floor, path, how to leave this floor). The last leg ends at the shop.
    def route(self, floor: str, xy, shop: str) -> List[Tuple[str, np.ndarray, str]]:
        here = self.floors[floor]
        start = here.nearest(xy)
        from_start, back = here.distances(start)
        best = (np.inf, None)
        for goal_floor, rings in self.shops[shop]:
            there = self.floors[goal_floor]
            to_shop, onward = there.distances(there.beside(rings))
            if goal_floor == floor:
                if to_shop[start] < best[0]:
                    best = to_shop[start], [(floor, here.path(start, onward), "")]
                continue
            for name, a in self.connectors.get(floor, []):
                for other, b in self.connectors.get(goal_floor, []):
                    if other != name or np.linalg.norm(a - b) > 3:
                        continue
                    leave, arrive = here.nearest(a), there.nearest(b)
                    cost = from_start[leave] + FLOOR_CHANGE + to_shop[arrive]
                    if cost < best[0]:
                        best = cost, (leave, arrive, name, goal_floor, onward)
        if best[1] is None:
            raise ValueError(f"No route to {shop}")
        if isinstance(best[1], list):
            return best[1]
        leave, arrive, name, goal_floor, onward = best[1]
        return [(floor, here.path(leave, back)[::-1], CONNECTORS[name]), (goal_floor, self.floors[goal_floor].path(arrive, onward), "")]


# Keep only the corners of a path (Douglas-Peucker).
def corners(path: np.ndarray, tolerance: float = 1.5) -> np.ndarray:
    if len(path) < 3:
        return path
    a, b = path[0], path[-1]
    along = b - a
    length = np.linalg.norm(along)
    off = np.linalg.norm(path - a, axis=1) if length == 0 else np.abs(along[0] * (path[:, 1] - a[1]) - along[1] * (path[:, 0] - a[0])) / length
    i = int(off.argmax())
    if off[i] <= tolerance:
        return np.array([a, b])
    return np.concatenate([corners(path[:i + 1], tolerance)[:-1], corners(path[i:], tolerance)])


def turn_words(before: np.ndarray, after: np.ndarray) -> str:
    angle = np.degrees(np.arctan2(before[0] * after[1] - before[1] * after[0], before @ after))    # left is positive
    if abs(angle) < 30:
        return "keep straight"
    return ("slight " if abs(angle) < 60 else "sharp " if abs(angle) > 130 else "") + ("left" if angle > 0 else "right")


def directions(legs, shop: str) -> List[str]:
    text = []
    for floor, path, leave in legs:
        moves = []
        for m in np.diff(corners(path), axis=0):      # join pieces that carry straight on
            if moves and turn_words(moves[-1], m) == "keep straight":
                moves[-1] = moves[-1] + m
            else:
                moves.append(m)
        for i, m in enumerate(moves):
            metres = f"{np.linalg.norm(m):.0f} m"
            text.append(f"{floor}: walk {metres}" if i == 0 else f"{floor}: {turn_words(moves[i - 1], m)}, then {metres}")
        text.append(f"Take the {leave} to {legs[-1][0]}" if leave else f"Arrive at {shop}")
    return text


# ---------------------------------------------------------------- does positioning error spoil the directions?

# From each test waypoint, head for shops on the same floor. Compare the first metres of the route from the
# true position with the route a user would be shown from the estimated position.
def evaluate(args) -> None:
    from mall_positioning import WALK_IDS
    from matched_benchmark import PointBootstrap
    wrong_floor = 0
    traces, plans = load_mall(None, Path(args.cache))
    rng = np.random.default_rng(0)
    rows = []
    config = Path(args.results) / "config.json"
    order = json.loads(config.read_text(encoding="utf-8"))["sites"] if config.exists() else ["site1", "site2"]
    for site in args.sites:
        mall, local = Mall(plans, site), [t for t in traces if t.site == site]
        scores = np.load(Path(args.results) / "predictions" / f"scores_{args.split}_{args.method}.npy")
        scores = scores[scores[:, 0] // WALK_IDS == order.index(site)]
        named = {f: [(n, rings) for n, places in mall.shops.items() for g, rings in places if g == f] for f in mall.floors}
        for f, graph in mall.floors.items():
            here = [r for r in scores if local[int(r[0]) % WALK_IDS].floor == f]
            if not here or not named[f]:
                continue
            for k in rng.permutation(len(named[f]))[:args.shops]:
                cost, onward = graph.distances(graph.beside(named[f][k][1]))
                for r in here:
                    t = local[int(r[0]) % WALK_IDS]
                    true, shown = graph.nearest(t.position(r[5])), graph.nearest(r[3:5])
                    a, b = graph.path(true, onward), graph.path(shown, onward)
                    if len(a) < 2 / graph.cell * 10:      # skip arrivals (under about 20 m)
                        continue
                    if not r[2]:
                        wrong_floor += 1
                        continue
                    ahead = lambda p: p[min(len(p) - 1, int(8 / graph.cell))] - p[0]
                    u, v = ahead(a), ahead(b)
                    angle = np.degrees(np.arccos(np.clip(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9), -1, 1)))
                    rows.append((r[0], angle < 45, angle > 135, r[1]))
    if not rows:
        raise ValueError("no named shops to walk to")
    rows = np.array(rows, dtype=float)
    boot = PointBootstrap(np.unique(rows[:, 0], return_inverse=True)[1], 2000)
    right, back = boot.interval(rows[:, 1]), boot.interval(rows[:, 2])
    near = {f"position error {a}-{b} m": round(float(rows[(rows[:, 3] >= a) & (rows[:, 3] < b), 1].mean()), 3) for a, b in ((0, 3), (3, 6), (6, 10), (10, 1000)) if ((rows[:, 3] >= a) & (rows[:, 3] < b)).any()}
    result = {"split": args.split, "method": args.method, "walks": int(len(np.unique(rows[:, 0]))), "directions_checked": len(rows),
              "right_direction": right, "opposite_direction": back, "right_direction_by_error": near,
              "right_direction_counting_wrong_floors_as_wrong": float(rows[:, 1].sum() / (len(rows) + wrong_floor))}
    print(json.dumps(result, indent=2))
    ensure_dir(Path(args.results))
    (Path(args.results) / f"navigation_{args.split}_{args.method}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


# Floor plans of one mall and the longest test walks on each floor, with the filter's position twice a second.
def write_demo(args) -> None:
    from mall_positioning import MagneticMap, WalkableMap, follow_walk, split_walks
    traces, plans = load_mall(None, Path(args.cache))
    local = {t.name: t for t in traces if t.site == args.site}
    results = Path(args.results)
    with np.load(results / "predictions" / f"{args.site}_new-walk_{args.method}.npz") as z:
        found = {k: z[k] for k in z.files}
    choices = json.loads((results / "choices.json").read_text(encoding="utf-8"))
    setting, gait = choices[f"{args.site}/new-walk/{args.method}"]["filter"], choices["gait"][f"{args.site}/new-walk"]
    setting = setting.get("+walk+magnetic", setting["+walk"])
    here = [t for t in traces if t.site == args.site]
    magnetic = MagneticMap(here, split_walks(here, "new-walk", json.loads((results / "config.json").read_text(encoding="utf-8")).get("split_seed", 0))[0])
    floors = [str(f) for f in found["floors"]]
    maps = {f: WalkableMap(plans[args.site, f]) for f in floors}
    shape = lambda ring: np.round(ring, 1).tolist()
    records = [{"type": "floor", "name": f, "w": plans[args.site, f].width, "h": plans[args.site, f].height,
                "outline": [shape(r) for r in plans[args.site, f].outline], "holes": [shape(r) for r in plans[args.site, f].holes],
                "units": [[html.unescape(n).strip(), [shape(r) for r in rings]] for n, rings in plans[args.site, f].units]} for f in floors]
    for f in floors:
        names = sorted({str(n) for n in found["walk"] if local[str(n)].floor == f}, key=lambda n: -local[n].waypoints[-1, 0])[:args.walks]
        for name in names:
            t, mine = local[name], np.flatnonzero(found["walk"] == name)
            ask = np.arange(0, t.waypoints[-1, 0], 0.5)
            beacons_only = ~np.isin(found["time"][mine], [s[0] for s in t.wifi])
            xy, fl = follow_walk(t, found["time"][mine], found["xy"][mine], found["sigma"][mine], maps, floors, found["floor"][mine], ask, setting, beacons_only, gait, magnetic=magnetic)
            ok = np.isfinite(xy[:, 0])
            records.append({"type": "walk", "floor": f, "t": ask[ok].tolist(), "est": np.round(xy[ok], 1).tolist(), "estFloor": fl[ok].tolist(),
                            "true": np.round(t.position(ask[ok]), 1).tolist()})
    out = Path(args.out)
    ensure_dir(out.parent)
    out.write_text("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in records) + "\n]\n", encoding="utf-8")
    print(f"Saved {len(records)} records to {out}")


def print_route(args) -> None:
    _, plans = load_mall(None, Path(args.cache))
    mall = Mall(plans, args.site)
    shop = mall.find(args.shop)
    print("\n".join(directions(mall.route(args.floor, (args.x, args.y), shop), shop)))


def main():
    p = argparse.ArgumentParser(description="Plan routes in the malls and check them against positioning error")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("route")
    r.add_argument("--cache", required=True)
    r.add_argument("--site", default="site2")
    r.add_argument("--floor", required=True)
    r.add_argument("--x", type=float, required=True)
    r.add_argument("--y", type=float, required=True)
    r.add_argument("--shop", required=True)
    r.set_defaults(func=print_route)
    e = sub.add_parser("evaluate")
    e.add_argument("--cache", required=True)
    e.add_argument("--results", required=True, help="Output folder of mall_positioning.py")
    e.add_argument("--split", default="new-walk")
    e.add_argument("--method", default="hybrid+walk+magnetic")
    e.add_argument("--sites", nargs="+", default=["site1", "site2"])
    e.add_argument("--shops", type=int, default=5, help="Destinations tried on each floor")
    e.set_defaults(func=evaluate)
    d = sub.add_parser("demo")
    d.add_argument("--cache", required=True)
    d.add_argument("--results", required=True, help="Output folder of mall_positioning.py")
    d.add_argument("--site", default="site2")
    d.add_argument("--method", default="hybrid")
    d.add_argument("--walks", type=int, default=3, help="Walks per floor")
    d.add_argument("--out", default="demo/mall.json")
    d.set_defaults(func=write_demo)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

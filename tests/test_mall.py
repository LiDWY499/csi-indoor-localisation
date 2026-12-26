import argparse
import json

import numpy as np
import pytest

pytest.importorskip("torch")

import mall_data as md  # noqa: E402
import mall_navigation as nav  # noqa: E402
import mall_positioning as mp  # noqa: E402
import walking_filter as wf  # noqa: E402


def square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)


# A 40 x 20 m floor with a block in the middle that has to be walked around.
def make_plan(shop="Shoes"):
    return md.FloorPlan(40, 20, [square(0, 0, 40, 20)], [], [("", [square(10, 4, 30, 16)]), (shop, [square(36, 8, 40, 12)]), ("dianti", [square(0, 8, 2, 12)])])


# Walks along the lower corridor. Signals fade with distance from 12 beacons on the walls.
def make_walk(k, floor="F1", day="2019-11-20", seconds=24):
    rng = np.random.default_rng(k)
    y = rng.uniform(1, 3)
    x0, x1 = (2, 38) if k % 2 else (38, 2)
    way = np.array([[t, x0 + (x1 - x0) * t / seconds, y] for t in np.linspace(0, seconds, 5)])
    t = md.Trace("site1", floor, f"walk{k}", "phone", day, 0.0, way)
    points = np.array([[x, s] for x in np.linspace(0, 40, 6) for s in (0, 20)])
    for when in np.arange(1, seconds, 2.0):
        d = np.linalg.norm(points - t.position(when), axis=1)
        rssi = -40 - 2 * d + rng.normal(0, 2, 12)
        t.wifi.append((when, [f"{floor}-{i}" for i in range(12)], rssi.astype(np.float32), np.ones(12, np.float32)))
    # Beacons at the same places, heard every half second and only within 12 m.
    heard = [(b, f"beacon:{floor}-{i}", -55 - 2.5 * d + rng.normal(0, 2)) for b in np.arange(0, seconds, 0.5)
             for i, d in enumerate(np.linalg.norm(points - t.position(b), axis=1)) if d < 12]
    when, names, rssi = zip(*heard)
    t.beacon_names, code = np.unique(names, return_inverse=True)
    t.beacon_names = t.beacon_names.tolist()
    t.beacons = np.array(when), code, np.array(rssi)
    t.scans = md.build_scans(t)
    n = int(36 / 0.65)
    t.steps = np.column_stack([np.linspace(0.2, seconds, n), np.ones(n), np.full(n, np.pi / 2 if x1 > x0 else -np.pi / 2)])
    return t


def write_raw(root):
    folder = root / "data" / "site1" / "F1"
    (folder / "path_data_files").mkdir(parents=True)
    rows = ["#\tstartTime:0", "#\tBrand:X\tModel:P1\tAndroidName:9"]
    for i in range(1000):                                        # 20 s at 50 Hz, 2 steps a second, phone facing east
        t = 1574559495000 + i * 20
        rows.append(f"{t}\tTYPE_ACCELEROMETER\t0\t0\t{9.8 + 3 * np.sin(2 * np.pi * 2 * i / 50)}\t3")
        rows.append(f"{t}\tTYPE_ROTATION_VECTOR\t0\t0\t{-np.sin(np.pi / 4)}\t3")
    for s, x in ((0, 1), (20, 27)):
        rows.append(f"{1574559495000 + s * 1000}\tTYPE_WAYPOINT\t{x}\t2")
    now = 1574559500000
    rows += [f"{now}\tTYPE_WIFI\tcafe\twifi\taa\t-50\t2412\t{now - 1000}", f"{now}\tTYPE_WIFI\told\tbb\t-60\t2412\t{now - 60000}",
             f"{now - 500}\tTYPE_BEACON\tU\t1\t2\t-56\t-80\t3.0\tcc\t{now - 500}", "broken"]
    (folder / "path_data_files" / "a.txt").write_text("\n".join(rows), encoding="utf-8")
    (folder / "floor_info.json").write_text(json.dumps({"map_info": {"width": 40, "height": 20}}))
    ring = lambda r: (r * [1e-5, 1e-5] + [120, 30]).tolist()
    (folder / "geojson_map.json").write_text(json.dumps({"features": [
        {"properties": {"name": "F1"}, "geometry": {"type": "MultiPolygon", "coordinates": [[ring(square(0, 0, 40, 20))]]}},
        {"properties": {"name": "Shoes"}, "geometry": {"type": "Polygon", "coordinates": [ring(square(36, 8, 40, 12))]}}]}))


def test_reading_a_recording(tmp_path):
    write_raw(tmp_path)
    (t,), plans = md.load_mall(tmp_path, jobs=1)
    assert t.day == "2019-11-24" and t.phone == "P1"
    assert 36 <= len(t.steps) <= 42                                          # 2 steps a second for 20 s
    assert np.allclose(np.degrees(t.steps[2:-2, 2]), 90, atol=1)             # east is 90 degrees from map north
    (when, names, rssi, age), = t.wifi and [s for s in t.scans if "aa" in s[1]]
    assert names == ["aa", "beacon:U:1:2:cc"]                                # tab in a network name; minute-old result dropped
    assert rssi.tolist() == [-50, -80] and np.allclose(age, [1.0, 0.5])
    assert np.allclose(plans["site1", "F1"].units[0][1][0], square(36, 8, 40, 12), atol=0.01)


def test_splits_keep_walks_apart_and_later_visits_for_testing():
    traces = [make_walk(k, day="2019-12-05" if k >= 20 else "2019-11-20") for k in range(32)]
    for k, t in enumerate(traces):
        t.start = float(k)
        t.phone = "other" if k >= 18 else "usual"
    for split in ("new-walk", "later-visit", "new-phone"):
        tr, va, te = mp.split_walks(traces, split, 0)
        assert sorted(tr + va + te) == list(range(32)) and tr and va and te
        assert split == "new-walk" or te == list(range(20 if split == "later-visit" else 18, 32))
    traces[-1].floor = "F9"                                                  # a floor without training walks cannot be tested
    assert 31 not in mp.split_walks(traces, "later-visit", 0)[2]
    assert mp.split_walks(traces[:25], "later-visit", 0) == ([], [], [])     # five later walks are too few
    for t in traces:
        t.day = "2019-11-20" if t.day < "2019-12" else "2019-11-24"
    assert mp.second_visit(traces) == ""                                     # four days apart is the same visit


def test_walking_filter_smooths_noisy_positions():
    plan, gain = make_plan(), []
    maps = {"F1": wf.WalkableMap(plan)}
    assert maps["F1"].allows(np.array([[5.0, 2.0], [20.0, 10.0], [60.0, 2.0]])).tolist() == [True, False, False]
    for k in range(6):
        t = make_walk(k)
        when = np.array([s[0] for s in t.scans])
        noisy = t.position(when) + np.random.default_rng(k).normal(0, 4, (len(when), 2))
        ask = when[4:]
        est, floor = wf.follow_walk(t, when, noisy, np.full(len(when), 5.0), maps, ["F1"], np.ones((len(when), 1)), ask, {"trust": 1.0, "drift": 0.1, "walls": True})
        e = lambda p: np.linalg.norm(p - t.position(ask), axis=1).mean()
        gain.append((e(est), e(noisy[4:])))
    gain = np.mean(gain, axis=0)
    assert gain[0] < 0.7 * gain[1]


def test_filter_never_uses_later_signals():
    t, maps = make_walk(1), {"F1": wf.WalkableMap(make_plan())}
    when = np.array([s[0] for s in t.scans])
    xy = t.position(when)
    changed = xy.copy()
    changed[6:] += 15
    run = lambda p: wf.follow_walk(t, when, p, np.full(len(p), 3.0), maps, ["F1"], np.ones((len(p), 1)), when[:6] + 0.5, wf.SETTINGS[0])[0]
    assert np.allclose(run(xy), run(changed))


def test_beacons_fill_the_gaps_when_wifi_stops():
    t = make_walk(3)
    few = md.build_scans(t, wifi_limit=2)
    has_wifi = [any(not n.startswith("beacon:") for n in s[1]) for s in few]
    assert sum(has_wifi) == 2 and len(few) >= 9                              # the walk lasts 24 s
    assert max(np.diff([s[0] for s in few])) <= md.WIFI_GAP + 2
    # A reading never reaches a scan taken before it.
    late = t.beacons[0] > 12
    t.beacons = tuple(c[~late] for c in t.beacons)
    cut = md.build_scans(t, wifi_limit=2)
    pairs = [(a, b) for a, b in zip(few, cut) if a[0] <= 12]
    assert pairs and all(a[1] == b[1] and np.allclose(a[2], b[2]) for a, b in pairs)


def test_steps_need_a_walking_rhythm():
    time = np.arange(0, 40, 0.02)
    size = 9.8 + np.where(time < 10, 3 * np.sin(2 * np.pi * 2 * time), 0)    # walk for 10 s, then stand
    for bump in (15, 21, 22, 30):                                            # and move the phone now and then
        size = size + 4 * np.exp(-((time - bump) / 0.1) ** 2)
    acc = np.column_stack([time, 0 * time, 0 * time, size])
    steps = md.find_steps(acc, np.column_stack([time, np.zeros((len(time), 3))]))
    assert 17 <= len(steps) <= 21 and steps[:, 0].max() < 11


def test_repeated_recordings_are_used_once():
    traces = [make_walk(k) for k in range(20)]
    traces[7].copy_of = traces[3].name
    assert 7 not in sum(mp.split_walks(traces, "new-walk", 0), [])


def test_benchmark_runs_every_model(tmp_path, monkeypatch):
    traces = [make_walk(k, floor=("F1", "F2")[k // 2 % 2]) for k in range(40)]
    plans = {("site1", f): make_plan() for f in ("F1", "F2")}
    monkeypatch.setattr(mp, "load_mall", lambda *a: (traces, plans))
    monkeypatch.setattr(wf, "SETTINGS", wf.SETTINGS[:2])
    args = mp.build_argparser().parse_args(["--out-dir", str(tmp_path), "--sites", "site1", "--splits", "new-walk", "--epochs", "8",
                                            "--rf-trees", "20", "--jobs", "1", "--bootstrap", "200", "--cpu"])
    everything = mp.run(args)
    rows = {r["method"]: r for r in everything if r["split"] == "new-walk"}
    assert set(rows) == {m + s for m in mp.MODELS for s in ("", "+walk")}
    assert {r["split"] for r in everything} == {"new-walk", "new-walk, Wi-Fi every 30 s", "new-walk, beacons only", "new-walk, four Wi-Fi scans"}
    assert rows["knn"]["floor_accuracy"] == 1.0 and rows["knn"]["median_m"] < 5
    assert rows["signal"]["median_m"] < 9                                    # guessing the middle gives about 9 m


def test_routes_go_around_walls_and_change_floor():
    plans = {("m", "F1"): make_plan("Shoes"), ("m", "F2"): make_plan("Books &amp; Co")}
    mall = nav.Mall(plans, "m")
    assert mall.find("book") == "Books & Co"
    with pytest.raises(KeyError):
        mall.find("zoo")
    (floor, path, leave), = mall.route("F1", (5, 10), "Shoes")
    assert floor == "F1" and not leave
    assert wf.WalkableMap(plans["m", "F1"]).allows(path).all()
    assert np.linalg.norm(path[-1] - [36, 10]) < 3
    assert 30 < np.linalg.norm(np.diff(path, axis=0), axis=1).sum() < 48     # straight through the block would be 31 m
    legs = mall.route("F1", (20, 2), "Books & Co")
    assert [leg[0] for leg in legs] == ["F1", "F2"] and legs[0][2] == "lift"
    text = nav.directions(legs, "Books & Co")
    assert "Take the lift to F2" in text and text[-1] == "Arrive at Books & Co"


def test_turn_words():
    north, east = np.array([0.0, 1.0]), np.array([1.0, 0.0])
    assert nav.turn_words(north, east) == "right" and nav.turn_words(east, north) == "left"
    assert nav.turn_words(north, north) == "keep straight" and nav.turn_words(north, -north + 0.1 * east) == "sharp right"


# ---------------------------------------------------------------- rules the results depend on

def run_benchmark(monkeypatch, folder, traces, splits, models=("knn",), plan=make_plan):
    plans = {("site1", f): plan() for f in {t.floor for t in traces}}
    monkeypatch.setattr(mp, "load_mall", lambda *a: (traces, plans))
    monkeypatch.setattr(wf, "SETTINGS", [{"trust": a, "drift": 0.3, "walls": True} for a in (0.15, 0.4, 1.0)])
    args = mp.build_argparser().parse_args(["--out-dir", str(folder), "--sites", "site1", "--splits", *splits, "--models", *models,
                                            "--epochs", "2", "--jobs", "1", "--bootstrap", "50", "--cpu"])
    rows = {(r["split"], r["method"]): r for r in mp.run(args)}
    return rows, json.loads((folder / "choices.json").read_text(encoding="utf-8"))


def test_test_walks_never_influence_a_choice(tmp_path, monkeypatch):
    traces = [make_walk(k) for k in range(40)]
    before, choices = run_benchmark(monkeypatch, tmp_path / "a", traces, ["new-walk"], ("knn", "signal", "hybrid"))
    for i in mp.split_walks(traces, "new-walk", 0)[2]:           # spoil the test walks: wrong places, wrong signals
        t, other = traces[i], make_walk(100 + i)
        t.wifi, t.beacons, t.scans = other.wifi, other.beacons, other.scans
        t.waypoints = t.waypoints + [0, 7, 3]
    after, spoiled = run_benchmark(monkeypatch, tmp_path / "b", traces, ["new-walk"], ("knn", "signal", "hybrid"))
    assert choices == spoiled
    assert after["new-walk", "knn"]["mean_m"] > before["new-walk", "knn"]["mean_m"] + 2


def test_a_split_does_not_depend_on_the_splits_before_it(tmp_path, monkeypatch):
    # The second visit walks through the block, where the plan has walls. That must not switch the walls off
    # for the test on the second visit.
    traces = [make_walk(k, day="2019-12-20" if k >= 24 else "2019-11-20") for k in range(40)]
    for k, t in enumerate(traces):
        t.start = float(k)
        if k >= 24:
            t.waypoints = t.waypoints + [0, 0, 8]
    alone, _ = run_benchmark(monkeypatch, tmp_path / "a", traces, ["later-visit"])
    second, choices = run_benchmark(monkeypatch, tmp_path / "b", traces, ["new-walk", "later-visit"])
    assert choices["walls_ignored"] == {"site1/new-walk": ["F1"]}         # the mixed training walks do not fit the plan
    assert alone["later-visit", "knn+walk"]["mean_m"] == second["later-visit", "knn+walk"]["mean_m"]


def test_step_length_and_plan_direction_are_learnt_from_training_walks():
    traces = [make_walk(k) for k in range(10)]
    length, spread, turn, turn_spread = wf.learn_gait(traces, list(range(10)))
    assert length == pytest.approx(0.65, abs=0.03) and spread == 0.1 and turn == pytest.approx(0, abs=0.02) and turn_spread == 0.1
    for t in traces:                                             # a detector that finds every step twice, and a plan turned by 170 degrees
        t.steps = np.repeat(t.steps, 2, axis=0) - [0, 0, np.radians(170)]
    length, _, turn, _ = wf.learn_gait(traces, list(range(10)))
    assert length == pytest.approx(0.33, abs=0.02) and np.degrees(turn) == pytest.approx(170, abs=1)
    assert wf.learn_gait(traces, [0, 1]) == wf.USUAL_GAIT        # too few walks to learn from


def test_filter_follows_a_phone_without_motion_data():
    t, maps = make_walk(1), {"F1": wf.WalkableMap(make_plan())}
    t.steps = np.zeros((0, 3))
    when = np.array([s[0] for s in t.scans])
    est, _ = wf.follow_walk(t, when, t.position(when), np.full(len(when), 3.0), maps, ["F1"], np.ones((len(when), 1)), when, {"trust": 1.0, "drift": 0.3, "walls": True})
    assert np.linalg.norm(est - t.position(when), axis=1)[3:].max() < 4      # it used to stay near the start of a 36 m walk


def test_a_mall_without_wifi_is_still_tested(tmp_path, monkeypatch):
    traces = [make_walk(k) for k in range(30)]
    for t in traces:
        t.wifi = []
        t.scans = md.build_scans(t)
    rows, _ = run_benchmark(monkeypatch, tmp_path, traces, ["new-walk"])
    assert rows["new-walk", "knn"]["median_m"] < 6 and rows["new-walk, beacons only", "knn"]["median_m"] < 6


def test_unnamed_recordings_take_no_part_in_the_phone_test():
    traces = [make_walk(k) for k in range(44)]
    for k, t in enumerate(traces):                               # most walks do not say which phone made them
        t.start, t.phone = float(k), "unknown" if k < 20 else "A" if k < 33 else "B"
    tr, va, te = mp.split_walks(traces, "new-phone", 0)
    assert te == list(range(33, 44)) and sorted(tr + va) == list(range(20, 33))
    for t in traces[20:33]:
        t.phone = "unknown"                                      # now only one phone is named
    assert mp.split_walks(traces, "new-phone", 0) == ([], [], [])


def test_directions_are_checked_against_the_true_position(tmp_path, monkeypatch):
    traces = [make_walk(k) for k in range(20)]
    plans = {("site1", "F1"): make_plan("Shoes")}
    monkeypatch.setattr(nav, "load_mall", lambda *a: (traces, plans))
    (tmp_path / "predictions").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"sites": ["site1"]}), encoding="utf-8")
    truth = np.concatenate([np.column_stack([np.full(5, k), np.zeros(5), np.ones(5), t.waypoints[:, 1:], t.waypoints[:, 0]]) for k, t in enumerate(traces)])

    def share(scores):
        np.save(tmp_path / "predictions" / "scores_new-walk_m.npy", scores)
        nav.evaluate(argparse.Namespace(cache="x", results=str(tmp_path), split="new-walk", method="m", sites=["site1"], shops=1))
        return json.loads((tmp_path / "navigation_new-walk_m.json").read_text(encoding="utf-8"))

    perfect = share(truth)
    assert perfect["right_direction"][0] == perfect["right_direction_counting_wrong_floors_as_wrong"] == 1.0
    wrong_floor = truth.copy()
    wrong_floor[::2, 2] = 0
    assert share(wrong_floor)["right_direction"][0] == 1.0
    assert share(wrong_floor)["right_direction_counting_wrong_floors_as_wrong"] < 0.7
    monkeypatch.setattr(nav, "load_mall", lambda *a: (traces, {("site1", "F1"): make_plan("")}))
    with pytest.raises(ValueError, match="no named shops"):
        share(truth)


def test_old_caches_are_refused(tmp_path):
    import pickle
    (tmp_path / "old.pkl").write_bytes(pickle.dumps(([], {})))
    with pytest.raises(SystemExit, match="another version"):
        md.load_mall(None, tmp_path / "old.pkl")
    md.save_cache(tmp_path / "new.pkl", [make_walk(0)], {})
    assert len(md.load_mall(None, tmp_path / "new.pkl")[0]) == 1


# ---------------------------------------------------------------- magnetic field

# A field that changes along the corridor, read by a phone that is off by a constant.
def add_magnetic(t, off=0.0):
    when = np.arange(0, t.waypoints[-1, 0], 0.2)
    x = t.position(when)[:, 0]
    t.magnetic = np.column_stack([when, -35 + 12 * np.sin(x / 2.5) + off, 25 + 9 * np.cos(x / 4) - off])
    return t


def test_magnetic_strength_ignores_how_the_phone_is_held():
    from scipy.spatial.transform import Rotation
    rng, time = np.random.default_rng(0), np.arange(0, 10, 0.02)
    turned = Rotation.random(random_state=1)
    field = np.array([5.0, 20.0, -40.0])                                     # east, north, up
    for r in (Rotation.identity(), turned):                                  # r takes phone axes to world axes
        q = r.as_quat()
        q = q if q[3] >= 0 else -q
        mag = np.column_stack([time, r.inv().apply(np.tile(field, (len(time), 1))) + rng.normal(0, 0.1, (len(time), 3))])
        out = md.magnetic_strength(mag, np.column_stack([time, np.tile(q[:3], (len(time), 1))]))
        assert np.allclose(out[:, 1:].mean(axis=0), [-40, np.hypot(5, 20)], atol=0.1)
    assert len(md.magnetic_strength(np.zeros((0, 4)), np.zeros((0, 4)))) == 0


def test_magnetic_map_corrects_wrong_steps():
    traces = [add_magnetic(make_walk(k), off=[-4, 0, 4][k % 3]) for k in range(30)]
    where, maps, gain = wf.MagneticMap(traces, list(range(20))), {"F1": wf.WalkableMap(make_plan())}, []
    assert 5 < where.offset.min() and where.offset.max() < 40                # the phones differ by 0 to 8, squared and averaged
    for t in traces[20:]:
        first, ask = np.array([1.0]), np.arange(10, 24, 2.0)                 # one signal at the start, then steps alone
        run = lambda s: wf.follow_walk(t, first, t.position(first), np.array([1.5]), maps, ["F1"], np.ones((1, 1)), ask,
                                       {"trust": 1.0, "drift": 0.3, "walls": True, **s}, gait=(0.5, 0.15, 0.0, 0.2), magnetic=where)[0]
        gain.append([np.linalg.norm(run(s) - t.position(ask), axis=1).mean() for s in ({}, {"magnetic": 0.3})])
    without, with_field = np.mean(gain, axis=0)
    assert with_field < 0.6 * without


def test_magnetic_readings_are_not_used_early():
    traces = [add_magnetic(make_walk(k)) for k in range(12)]
    where, maps, t = wf.MagneticMap(traces, list(range(10))), {"F1": wf.WalkableMap(make_plan())}, traces[11]
    when = np.array([s[0] for s in t.scans])
    run = lambda: wf.follow_walk(t, when, t.position(when), np.full(len(when), 4.0), maps, ["F1"], np.ones((len(when), 1)), when[:6] + 0.5,
                                 {"trust": 0.4, "drift": 0.3, "walls": True, "magnetic": 0.3}, magnetic=where)[0]
    before = run()
    t.magnetic[t.magnetic[:, 0] > when[5] + 0.5, 1:] += 50
    assert np.allclose(before, run())


def test_benchmark_adds_the_magnetic_field_without_changing_the_rest(tmp_path, monkeypatch):
    plain, choices = run_benchmark(monkeypatch, tmp_path / "a", [make_walk(k) for k in range(40)], ["new-walk"])
    traces = [add_magnetic(make_walk(k)) for k in range(40)]
    rows, with_field = run_benchmark(monkeypatch, tmp_path / "b", traces, ["new-walk"])
    assert set(rows) - set(plain) == {(s, "knn+walk+magnetic") for s in ("new-walk", "new-walk, Wi-Fi every 30 s", "new-walk, beacons only", "new-walk, four Wi-Fi scans")}
    assert all(rows[k] == plain[k] for k in plain)
    assert with_field["site1/new-walk/knn"]["filter"]["+walk"] == choices["site1/new-walk/knn"]["filter"]["+walk"]
    for i in mp.split_walks(traces, "new-walk", 0)[2]:                       # spoil the field in the test walks only
        traces[i].magnetic[:, 1:] = 0
    spoiled, same = run_benchmark(monkeypatch, tmp_path / "c", traces, ["new-walk"])
    assert same == with_field
    assert spoiled["new-walk", "knn+walk+magnetic"] != rows["new-walk", "knn+walk+magnetic"]


def test_a_recording_without_waypoints_can_be_read(tmp_path):
    write_raw(tmp_path)
    path, = tmp_path.glob("data/site1/F1/path_data_files/*.txt")
    lines = [line for line in path.read_text().splitlines() if "WAYPOINT" not in line]
    with pytest.raises(ValueError, match="fewer than two waypoints"):
        md.parse_trace(lines, "site1", "F1", "x")
    t = md.parse_trace(lines, "site1", "", "x", need_waypoints=False)
    assert t.waypoints[-1, 0] == pytest.approx(20, abs=0.1) and len(t.wifi) == 1 and len(t.steps) > 30

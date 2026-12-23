import json

import numpy as np
import pytest

pytest.importorskip("torch")

import mall_data as md  # noqa: E402
import mall_navigation as nav  # noqa: E402
import mall_positioning as mp  # noqa: E402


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
    maps = {"F1": mp.WalkableMap(plan)}
    assert maps["F1"].allows(np.array([[5.0, 2.0], [20.0, 10.0], [60.0, 2.0]])).tolist() == [True, False, False]
    for k in range(6):
        t = make_walk(k)
        when = np.array([s[0] for s in t.scans])
        noisy = t.position(when) + np.random.default_rng(k).normal(0, 4, (len(when), 2))
        ask = when[4:]
        est, floor = mp.follow_walk(t, when, noisy, np.full(len(when), 5.0), maps, ["F1"], np.ones((len(when), 1)), ask, {"trust": 1.0, "drift": 0.1, "walls": True})
        e = lambda p: np.linalg.norm(p - t.position(ask), axis=1).mean()
        gain.append((e(est), e(noisy[4:])))
    gain = np.mean(gain, axis=0)
    assert gain[0] < 0.7 * gain[1]


def test_filter_never_uses_later_signals():
    t, maps = make_walk(1), {"F1": mp.WalkableMap(make_plan())}
    when = np.array([s[0] for s in t.scans])
    xy = t.position(when)
    changed = xy.copy()
    changed[6:] += 15
    run = lambda p: mp.follow_walk(t, when, p, np.full(len(p), 3.0), maps, ["F1"], np.ones((len(p), 1)), when[:6] + 0.5, mp.SETTINGS[0])[0]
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
    monkeypatch.setattr(mp, "SETTINGS", mp.SETTINGS[:2])
    args = mp.build_argparser().parse_args(["--out-dir", str(tmp_path), "--sites", "site1", "--splits", "new-walk", "--epochs", "8",
                                            "--rf-trees", "20", "--jobs", "1", "--bootstrap", "200", "--cpu"])
    everything = mp.run(args)
    rows = {r["method"]: r for r in everything if r["split"] == "new-walk"}
    assert set(rows) == {m + s for m in mp.MODELS for s in ("", "+walk")}
    assert {r["split"] for r in everything} == {"new-walk", "new-walk, limited Wi-Fi", "the same, beacons ignored"}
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
    assert mp.WalkableMap(plans["m", "F1"]).allows(path).all()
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


def test_nexmon_capture_reader(tmp_path):
    import struct
    import csi_extra_datasets as extra
    iq = np.zeros((64, 2), dtype="<i2")
    iq[:, 0] = np.arange(64)                                     # bin k has amplitude k
    body = b"\x11" * 4 + bytes(14) + iq.tobytes()
    packet = bytes(42) + body
    path = tmp_path / "x.pcap"
    path.write_bytes(bytes(24) + (struct.pack("<IIII", 1, 0, len(packet), len(packet)) + packet) * 3)
    X = extra.read_nexmon(path)
    assert X.shape == (3, 56)
    assert X[0].tolist() == list(range(36, 64)) + list(range(1, 29))     # negative frequencies first, no centre bin


def test_spacing_split_tests_the_points_furthest_from_training():
    import csi_extra_datasets as extra
    xy = np.array([(x / 100, y) for y in (0.0, 0.5) for x in range(201)])
    for spacing in (0.02, 0.1, 0.5):
        tr, va, te, _ = extra.spacing_split(xy, spacing)
        gap = np.abs(xy[te][:, None] - xy[tr][None]).sum(axis=2).min(axis=1)
        assert np.allclose(gap, spacing / 2) and not set(tr) & set(te)


def test_uji_reader(tmp_path):
    import uji_benchmark as uji
    head = "WAP001,WAP002,LONGITUDE,LATITUDE,FLOOR,BUILDINGID,SPACEID,RELATIVEPOSITION,USERID,PHONEID,TIMESTAMP"
    (tmp_path / "t.csv").write_text(head + "\n-60,100,-7690,4864750,2,1,0,0,3,4,1370000000\n100,100,-7690,4864750,2,1,0,0,3,4,1370000000\n")
    traces, groups = uji.read_uji(tmp_path / "t.csv")
    assert len(traces) == len(groups) == 1                       # a scan that heard nothing is dropped
    assert traces[0].floor == "building 1 floor 2" and traces[0].scans[0][1] == ["WAP001"]
    assert np.allclose(traces[0].waypoints[0, 1:], [10, 10])

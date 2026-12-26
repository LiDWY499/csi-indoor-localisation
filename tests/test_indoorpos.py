import csv
import json
import pickle
import re
import shutil

import numpy as np
import pytest

pytest.importorskip("torch")

import indoorpos as ip  # noqa: E402
from simulate_building import simulate  # noqa: E402


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    root = tmp_path_factory.mktemp("simulated")
    simulate(root / "building", root / "lost", walks=32, seed=3)
    ip.main(["fit", "--data", str(root / "building"), "--model", str(root / "b.model"), "--jobs", "1"])
    return root


@pytest.fixture
def small(simulated, tmp_path):
    shutil.copytree(simulated / "building" / "F1", tmp_path / "b" / "F1")
    return tmp_path / "b"


def test_a_new_recording_is_followed_on_the_right_floor(simulated, tmp_path):
    ip.main(["locate", "--model", str(simulated / "b.model"), "--walk", str(simulated / "lost"), "--out", str(tmp_path / "t.csv")])
    true = {float(r["time"]): r for r in rows(simulated / "lost" / "true_positions.csv")}
    found = [(r, true[float(r["time"])]) for r in rows(tmp_path / "t.csv") if float(r["time"]) in true]
    assert len(found) > 0.9 * len(true) and np.mean([a["floor"] == b["floor"] for a, b in found]) > 0.95
    assert np.median([np.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"])) for a, b in found]) < 3


def test_positions_never_depend_on_what_comes_later(simulated, tmp_path):
    short = tmp_path / "short"
    shutil.copytree(simulated / "lost", short)
    for name in ("signals.csv", "motion.csv"):
        table = rows(short / name)
        with open(short / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(r for r in table if float(r["time"]) < 30)
    model = ip.load_model(simulated / "b.model")
    full, cut = (ip.follow(model, ip.read_walk(p, "b", need_waypoints=False)) for p in (simulated / "lost", short))
    start = min(float(r["time"]) for r in rows(simulated / "lost" / "signals.csv") + rows(simulated / "lost" / "motion.csv"))
    early = [(a, b) for a, b in zip(full, cut) if a[0] + start < 28]      # a step is certain up to a second after it
    assert len(early) > 20 and np.allclose([a[2:] for a, _ in early], [b[2:] for _, b in early])


def test_accuracy_report(simulated, tmp_path, capsys):
    ip.main(["test", "--data", str(simulated / "building"), "--out", str(tmp_path / "out"), "--jobs", "1"])
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Walks on the same days" in text and "+ magnetic field" in text and "Android's limit" in text and "beacons only" in text
    assert "only 8 walks come from a visit at least a week later, and 10 are needed" in text
    assert "Nothing is missing" in capsys.readouterr().out


def test_simplest_recordings_work(small):
    # No plan, motion, names or dates, and every recording starts its clock at zero.
    (small / "F1" / "plan.json").unlink()
    for folder in small.glob("F1/*/"):
        (folder / "motion.csv").unlink()
        (folder / "info.json").unlink()
    name, traces, plans, notes = ip.read_building(small)
    assert len(traces) == 16 and not notes and not any(t.copy_of for t in traces) and len({t.start for t in traces}) == 16
    text = "\n".join(ip.report(name, traces, plans, notes))
    assert "no rooms or walls" in text and "No steps were found" in text and "At least 20 walks" in text
    model = ip.learn(name, traces, plans, jobs=1)
    walk = traces[0]
    again = ip.read_walk(small / "F1" / walk.name, name, need_waypoints=False)
    assert np.median([np.hypot(*(np.array(r[2:]) - walk.position(again.clock + r[0]))) for r in ip.follow(model, again)]) < 6


def test_copied_recordings_are_found(small):
    shutil.copytree(small / "F1" / "walk00", small / "F1" / "walk99")
    _, traces, _, _ = ip.read_building(small)
    assert [t.name for t in traces if t.copy_of] == ["walk99"]
    assert "copies of others" in "\n".join(ip.report(*ip.read_building(small)))


@pytest.mark.parametrize("name, text, message", [
    ("signals.csv", "time,kind,id\n1,wifi,a\n", "column rssi not found"),
    ("signals.csv", "time,kind,id,rssi\n1,wifi,a,strong\n", "line 2, rssi: 'strong' is not a number"),
    ("signals.csv", "time;kind;id;rssi\n1;wifi;a;-50\n", "separated by semicolons"),
    ("signals.csv", "time,kind,id,rssi,age\n1,wifi,a,-50,1500\n", "typical age is 1500"),
    ("waypoints.csv", "time,x,y\n0,0,48,93\n5,0,50,10\n", "Decimal numbers need a point"),
    ("waypoints.csv", "time,x,y\n0,1,2\n1777888800000,3,4\n", "They must be in seconds"),
    ("motion.csv", "time,ax,ay,az,qx,qy,qz\n0,0,0,1,0,0,0\n1,0,0,1,0,0,0\n", "with gravity included"),
    ("info.json", "{\"start\": \"4 May\"}", "must look like 2026"),
    ("info.json", "{", "not valid JSON"),
    ("signals.csv", "time,kind,id,rssi\n1,wlan,a,-50\n", "kind must be wifi or beacon"),
    ("signals.csv", "time,kind,id,rssi\n1,wifi,a,50\n", "must be in dBm"),
    ("signals.csv", "", "no rows"),
    ("waypoints.csv", "time,x,y\n1,2,3\n", "at least two waypoints"),
])
def test_faulty_recordings_are_named_and_left_out(small, name, text, message):
    (small / "F1" / "walk02" / name).write_text(text, encoding="utf-8")
    _, traces, _, notes = ip.read_building(small)
    assert len(traces) == 15 and len(notes) == 1 and message in notes[0] and "walk02" in notes[0]


def test_unusable_input_gets_a_plain_message(small, simulated, tmp_path):
    with pytest.raises(SystemExit, match="is not a folder"):
        ip.main(["check", "--data", str(tmp_path / "nothing")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="No recordings found"):
        ip.main(["check", "--data", str(tmp_path / "empty")])
    with pytest.raises(SystemExit, match="Too few walks to test: 16"):
        ip.main(["test", "--data", str(small), "--out", str(tmp_path / "o")])
    (small / "F1" / "plan.json").write_text(json.dumps({"rooms": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="plan.json cannot be read"):
        ip.main(["check", "--data", str(small)])
    (tmp_path / "old.model").write_bytes(pickle.dumps({"format": 0}))
    with pytest.raises(SystemExit, match="Run fit again"):
        ip.main(["locate", "--model", str(tmp_path / "old.model"), "--walk", str(small / "F1" / "walk00")])
    strange = tmp_path / "strange"
    strange.mkdir()
    (strange / "signals.csv").write_text("time,kind,id,rssi\n0,wifi,x,-50\n5,wifi,y,-60\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="None of the signals"):
        ip.main(["locate", "--model", str(simulated / "b.model"), "--walk", str(strange), "--out", str(tmp_path / "t.csv")])


# Change columns of one file in every recording.
def change(building, name, **new):
    for path in building.glob(f"*/*/{name}"):
        table = rows(path)
        for r in table:
            r.update({k: f(float(r[k])) for k, f in new.items()})
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


def keep_waypoints(building, choose):
    for path in building.glob("*/*/waypoints.csv"):
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join([lines[0], *choose(lines[1:])]) + "\n", encoding="utf-8")


def change_plan(building, f):
    d = json.loads((building / "F1" / "plan.json").read_text(encoding="utf-8"))
    d["outline"], d["rooms"] = [f(*p) for p in d["outline"]], [{**r, "shape": [f(*p) for p in r["shape"]]} for r in d["rooms"]]
    (building / "F1" / "plan.json").write_text(json.dumps(d), encoding="utf-8")


def flipped(b):
    change(b, "waypoints.csv", y=lambda y: 40 - y)
    change_plan(b, lambda x, y: [x, 40 - y])


@pytest.mark.parametrize("spoil, message", [
    (lambda b: None, None),
    (flipped, "does not match the marked route"),
    (lambda b: change(b, "signals.csv", time=lambda t: t + 30), "of the signals were recorded before the first or after the last waypoint"),
    (lambda b: keep_waypoints(b, lambda lines: lines[1:-1]), "of the signals were recorded before"),
    (lambda b: keep_waypoints(b, lambda lines: lines[::2]), "the walker turned between two waypoints"),
    (lambda b: change(b, "waypoints.csv", x=lambda x: 100 * x, y=lambda y: 100 * y), "which is not walking"),
    (lambda b: [p.unlink() for p in list(b.glob("*/*/signals.csv"))[:3]], "signals.csv is missing"),
    (lambda b: [p.write_text("\n".join(line for line in p.read_text().splitlines() if "beacon" not in line)) for p in b.glob("*/*/signals.csv")], "There are no beacons"),
])
def test_check_finds_what_would_spoil_the_result(small, spoil, message):
    spoil(small)
    text = "\n".join(ip.report(*ip.read_building(small)))
    important = [line for line in text.split("\n") if "IMPORTANT" in line]
    if message is None:
        assert not important and "copies" not in text
    else:
        assert message in text


def test_a_map_may_start_anywhere_and_face_any_way(small, tmp_path):
    turn = lambda x, y: [500000 - y, -300 + x]                               # a quarter turn, far from zero, partly negative
    for path in small.glob("*/*/waypoints.csv"):
        t = [(r["time"], *turn(float(r["x"]), float(r["y"]))) for r in rows(path)]
        path.write_text("time,x,y\n" + "\n".join(",".join(map(str, r)) for r in t) + "\n", encoding="utf-8")
    change_plan(small, turn)
    name, traces, plans, notes = ip.read_building(small)
    text = "\n".join(ip.report(name, traces, plans, notes))
    assert "IMPORTANT" not in text and "inside rooms" not in text
    model = ip.learn(name, traces, plans, jobs=1)
    assert np.degrees(model["gait"][2]) == pytest.approx(15 - 90, abs=6) and model["maps"]["F1"].free.any()


def test_units_stop_a_test_before_it_starts(small, tmp_path):
    change(small, "waypoints.csv", x=lambda x: 100 * x, y=lambda y: 100 * y)
    with pytest.raises(SystemExit, match="units must be put right"):
        ip.main(["fit", "--data", str(small), "--model", str(tmp_path / "m")])


def test_dates_are_never_guessed(small):
    for k, path in enumerate(small.glob("*/*/info.json")):                   # clocks that start anywhere say nothing about the date
        path.unlink()
        for name, columns in (("signals.csv", ["time"]), ("motion.csv", ["time"]), ("waypoints.csv", ["time"])):
            table = rows(path.parent / name)
            with open(path.parent / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(table[0]))
                w.writeheader()
                w.writerows({**r, "time": float(r["time"]) + 1e6 * k} for r in table)
    _, traces, _, notes = ip.read_building(small)
    assert not notes and {t.day for t in traces} == {""} and ip_second_visit(traces) == ""
    assert "carry no date" in "\n".join(ip.in_words([], "knn", traces))


def ip_second_visit(traces):
    import mall_positioning
    return mall_positioning.second_visit(traces)


def test_a_model_holds_no_recordings(simulated):
    model = ip.load_model(simulated / "b.model")
    text = pickle.dumps(model)
    assert b"walk0" not in text and b"Simulated phone" not in text and b"2026-05" not in text


def test_locate_explains_itself(simulated, tmp_path, capsys):
    go = lambda *extra, model=simulated / "b.model", walk=simulated / "lost": ip.main(["locate", "--model", str(model), "--walk", str(walk), "--out", str(tmp_path / "new" / "t.csv"), *extra])
    for problem, kwargs, extra in (("not found. Make it", {"model": tmp_path / "none"}, []), ("is not a model file", {"model": simulated / "lost" / "signals.csv"}, []), ("more than 0", {}, ["--every", "0"]),
                                   ("signals.csv is missing", {"walk": tmp_path}, []), ("No such file", {"walk": tmp_path / "x.txt"}, [])):
        with pytest.raises(SystemExit, match=problem):
            go(*extra, **kwargs)
    go()
    assert (tmp_path / "new" / "t.csv").exists()


def test_locate_warns_when_the_wifi_has_changed(simulated, tmp_path, capsys):
    changed = tmp_path / "changed"
    shutil.copytree(simulated / "lost", changed)
    go = lambda walk: ip.main(["locate", "--model", str(simulated / "b.model"), "--walk", str(walk), "--out", str(tmp_path / "t.csv")])
    go(changed)
    assert "WARNING" not in capsys.readouterr().out
    text = (changed / "signals.csv").read_text(encoding="utf-8")
    (changed / "signals.csv").write_text(re.sub(r"wifi-(\d*[02468])\b", r"new-\1", text), encoding="utf-8")      # half of the access points were replaced
    go(changed)
    assert "knows only" in capsys.readouterr().out

import csv
import json
import pickle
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
    assert "Walks on the same days" in text and "+ magnetic field" in text and "without beacons" in text
    assert "record a few walks on a later day" in text                       # too few later walks here to test them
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
    found = ip.follow(model, ip.read_walk(small / "F1" / walk.name, name, need_waypoints=False))
    assert np.median([np.hypot(*(np.array(r[2:]) - walk.position(r[0]))) for r in found]) < 6


def test_copied_recordings_are_found(small):
    shutil.copytree(small / "F1" / "walk00", small / "F1" / "walk99")
    _, traces, _, _ = ip.read_building(small)
    assert [t.name for t in traces if t.copy_of] == ["walk99"]


@pytest.mark.parametrize("name, text, message", [
    ("signals.csv", "time,kind,id\n1,wifi,a\n", "column rssi not found"),
    ("signals.csv", "time,kind,id,rssi\n1,wifi,a,strong\n", "must be numbers"),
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

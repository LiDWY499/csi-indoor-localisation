import json
import zipfile
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("torch")

import mall_data as md  # noqa: E402
import mloc_benchmark as mloc  # noqa: E402
from test_mall import make_walk, square  # noqa: E402

PHONES = {"A": ("BMI160 Accelerometer", "BMI160 Gyroscope", "AK09911 Magnetometer"), "B": ("lsm6dsm", "lsm6dsm gyro", "akm09918")}


# The text of a recording in the dataset's format, without a phone model.
def raw_walk(k, phone="A", day="2019-11-20"):
    t = make_walk(k)
    start = int(datetime.fromisoformat(f"{day}T12:00:00+08:00").timestamp() * 1000) + k * 60_000
    rows = [f"#\tstartTime:{start}", "#\tSiteID:x\tFloorId:y"]
    rows += [f"#\ttype:{n}\tname:{name}\tversion:1\tvendor:v" for n, name in zip((1, 4, 2), PHONES[phone])]
    east = 1 if k % 2 else -1
    for i in range(0, 24_000, 40):
        rows.append(f"{start + i}\tTYPE_ACCELEROMETER\t0\t0\t{9.8 + 3 * np.sin(2 * np.pi * 2.3 * i / 1000):.3f}\t3")
        rows.append(f"{start + i}\tTYPE_ROTATION_VECTOR\t0\t0\t{-east * np.sin(np.pi / 4):.4f}\t3")
    rows += [f"{start + int(s * 1000)}\tTYPE_WAYPOINT\t{x:.2f}\t{y:.2f}" for s, x, y in t.waypoints]
    for when, names, rssi, _ in t.wifi:
        now = start + int(when * 1000)
        rows += [f"{now}\tTYPE_WIFI\tnet\t{n}\t{r:.0f}\t2412\t{now - 1000}" for n, r in zip(names, rssi)]
    for when, code, rssi in zip(*t.beacons):
        now = start + int(when * 1000)
        rows.append(f"{now}\tTYPE_BEACON\tU\t1\t{code}\t-56\t{rssi:.0f}\t3.0\tmac{code}\t{now}")
    return "\n".join(rows) + "\n"


def write_zip(path):
    ring = lambda r: (r * [1e-5, 1e-5] + [120, 30]).tolist()
    plan = json.dumps({"features": [{"properties": {"name": n}, "geometry": {"type": "Polygon", "coordinates": [ring(r)]}}
                                    for n, r in (("F1", square(0, 0, 40, 20)), ("Shoes", square(36, 8, 40, 12)), ("", square(10, 4, 30, 16)))]})
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for mall, walks in (("twophones", 34), ("noplan", 22), ("tiny", 6)):
            for k in range(walks):
                other = mall == "twophones" and k >= 22
                z.writestr(f"data/{mall}/F1/path_data_files/w{k:02d}.txt", raw_walk(k, "B" if other else "A", "2019-12-20" if other else "2019-11-20"))
            if mall != "noplan":
                z.writestr(f"data/{mall}/F1/floor_info.json", json.dumps({"map_info": {"width": 40, "height": 20}}))
                z.writestr(f"data/{mall}/F1/geojson_map.json", plan)
        z.writestr("data/twophones/F1/path_data_files/broken.txt", "#\tstartTime:1\n1\tTYPE_WAYPOINT\t1\t1\n")
        z.writestr("data/twophones/F2/path_data_files/alone.txt", raw_walk(90))
        z.writestr("__MACOSX/data/twophones/F1/path_data_files/._w00.txt", "junk")
    return str(path)


def test_phone_is_recognised_by_its_sensors():
    lines = raw_walk(1, "B").splitlines(keepends=True)
    t = md.parse_trace(lines, "m", "F1", "w")
    assert t.phone == "lsm6dsm / lsm6dsm gyro / akm09918" and t.day == "2019-11-20"
    assert len(t.wifi) == 12 and len(t.steps) > 40
    assert md.phone_of(["#\tBrand:X\tModel:P1\tAndroid:9\n", lines[2]]) == "P1"


def test_malls_run_resume_and_combine(tmp_path, capsys):
    data, out = write_zip(tmp_path / "MLoc.zip"), tmp_path / "out"
    mloc.main(["inventory", "--data", data, "--out-dir", str(out), "--jobs", "2"])
    text = (out / "inventory.md").read_text(encoding="utf-8")
    assert "| twophones | 2 | 35 | 2 | 2 | 7 | 12 | 12 |" in text and "| tiny | 1 | 6 | 1 | 1 | - | - | - |" in text
    assert "3 malls, 63 walks, 2 kinds of phone, 1 recordings that cannot be used" in text

    command = ["run", "--data", data, "--out-dir", str(out), "--models", "knn", "signal", "hybrid", "--epochs", "2", "--jobs", "2", "--cpu"]
    mloc.main(command)
    log = capsys.readouterr().out
    assert log.index("[1/2] twophones") < log.index("[2/2] noplan")          # malls with other phones come first
    assert not list((out / "malls").glob("*/error.txt")) and not list((out / "cache").iterdir())
    notes = {m: " ".join(json.loads((out / "malls" / m / "done.json").read_text())["notes"]) for m in ("twophones", "noplan")}
    assert "broken.txt" in notes["twophones"] and "F2: left out, only 1 walks" in notes["twophones"]
    assert "no floor plan" in notes["noplan"]
    assert json.loads((out / "malls" / "noplan" / "done.json").read_text())["walks"] == 22      # none lost in the second mall
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "2 malls finished" in text and "| lsm6dsm / lsm6dsm gyro / akm09918 | 1 | 12 |" in text
    assert "| New phone - usual phones | 1 |" in text and "| Limited Wi-Fi: beacons used - ignored | 2 |" in text

    before = {p: p.stat().st_mtime_ns for p in out.glob("malls/*/done.json")}
    (out / "malls" / "noplan" / "done.json").unlink()                        # as if it had been interrupted
    mloc.main(command)
    assert "twophones: already finished" in capsys.readouterr().out
    after = {p: p.stat().st_mtime_ns for p in out.glob("malls/*/done.json")}
    assert before.keys() == after.keys() and sum(before[p] == after[p] for p in before) == 1
    with pytest.raises(SystemExit, match="other settings"):
        mloc.main(command[:-3] + ["--seed", "1", "--cpu"])


def test_every_walk_is_read_from_a_zip_that_is_already_open(tmp_path):
    data = write_zip(tmp_path / "MLoc.zip")
    members = mloc.list_members(data)
    mloc.open_text(data, members[-1]).read(10)                               # the parent process has it open, as after the first mall
    for _ in range(3):
        walks, notes = mloc.prepare(data, "twophones", members, tmp_path / "c.pkl", jobs=4)
        assert len(walks) == 34 and len(notes) == 2


def test_a_mall_with_many_broken_recordings_fails(tmp_path):
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        for k in range(20):
            z.writestr(f"m/F1/path_data_files/{k}.txt", raw_walk(k) if k < 15 else "junk")
    with pytest.raises(RuntimeError, match="5 of 20 recordings could not be read"):
        mloc.prepare(str(tmp_path / "x.zip"), "m", mloc.list_members(str(tmp_path / "x.zip")), tmp_path / "c.pkl", jobs=2)


def test_other_archives_are_refused(tmp_path):
    (tmp_path / "x.7z").write_bytes(b"7z")
    with pytest.raises(SystemExit, match="Unpack it"):
        mloc.main(["inventory", "--data", str(tmp_path / "x.7z"), "--out-dir", str(tmp_path / "o")])


def test_intervals_resample_malls():
    assert mloc.across([1, 2, 3]) == "2.00"                                  # too few malls for an interval
    low, high = eval(mloc.across([4, 5, 6, 5, 4, 6, 5, 5]).split(" ", 1)[1])
    assert 4.3 < low < 5 < high < 5.7


def test_explain_tells_new_ground_and_a_moved_plan_apart():
    def scores(traces, ids, move):
        rows = [np.column_stack([np.full(5, i), np.full(5, np.linalg.norm(move)), np.ones(5), traces[i].waypoints[:, 1:] + move, traces[i].waypoints[:, 0]]) for i in ids]
        return np.concatenate(rows)

    traces = [make_walk(k, day="2019-12-20" if k >= 24 else "2019-11-20") for k in range(40)]
    row, = mloc.explain_mall(traces, {"later-visit": scores(traces, range(24, 40), np.array([6.0, 0.0]))})
    assert row["largest_floor_shift"] == pytest.approx(6) and row["median_error_after_shift"] == pytest.approx(0, abs=1e-6)
    assert row["beyond_5m"] == 0 and row["strong_wifi_known"] == 1 and row["beacons_known"] == 1 and row["days_after_last_training_walk"] == 30
    for t in traces[24:]:
        t.waypoints = t.waypoints + [0, 0, 14]                               # the second visit uses the other corridor
        t.wifi = [(when, ["new" + n for n in names], rssi, age) for when, names, rssi, age in t.wifi]
    row, = mloc.explain_mall(traces, {"later-visit": scores(traces, range(24, 40), np.array([6.0, 0.0]))})
    assert row["beyond_5m"] == 1 and row["median_error_on_covered_ground"] is None and row["strong_wifi_known"] == 0


def test_differences_use_waypoints_both_could_score():
    a = np.array([[1, 5.0, 1, 0, 0, 0.0], [1, 7.0, 1, 0, 0, 4.0], [2, 100.0, 1, 0, 0, 0.0]])
    b = np.array([[1, 1.0, 1, 0, 0, 0.0], [1, 2.0, 1, 0, 0, 4.0]])
    assert mloc.on_shared_waypoints(a, b) == (6.0, 1.5)


def test_inventory_survives_a_malformed_recording(tmp_path, capsys):
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        for k in range(6):
            z.writestr(f"m/F1/path_data_files/{k}.txt", raw_walk(k))
        z.writestr("m/F1/path_data_files/bad.txt", "#\tstartTime:1\n\x00\x00junk\tTYPE_WAYPOINT\t1\t1\n")
        z.writestr("m/F1/path_data_files/deeper/7.txt", raw_walk(7))
    mloc.main(["inventory", "--data", str(tmp_path / "x.zip"), "--out-dir", str(tmp_path / "o"), "--jobs", "1"])
    log = capsys.readouterr().out
    assert "1 text files are not where recordings are expected" in log and "6 walks, 1 kinds of phone, 1 recordings that cannot be used" in log

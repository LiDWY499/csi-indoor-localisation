import json
import zipfile
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("torch")

import mall_data as md  # noqa: E402
import mall_positioning as mp  # noqa: E402
import mall_studies as studies  # noqa: E402
import mloc_benchmark as mloc  # noqa: E402
from test_mall import make_plan, make_walk, square  # noqa: E402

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
    assert "| New phone - usual phone | 1 |" in text and "| new-walk, beacons only - all Wi-Fi | 2 |" in text
    assert "| beacons 0 %, Wi-Fi every 30 s | 2 |" in text and "| new-walk: random place |" in text
    changes = {line.split(",")[0] for line in (out / "summary_changes.csv").read_text(encoding="utf-8").splitlines()}
    assert {"survey 50 %", "Hybrid - k-NN", "without plan"} <= changes
    assert (out / "malls" / "noplan" / "models" / "noplan_new-walk_signal.pt").exists()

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


def test_studies_hide_what_they_say(tmp_path, monkeypatch):
    # Half of the walks were made in one session and half a day later.
    traces = [make_walk(k) for k in range(40)]
    for k, t in enumerate(traces):
        t.start = 60.0 * k + (86400 if k >= 20 else 0)
    plans = {("site1", "F1"): make_plan()}
    monkeypatch.setattr(mp, "load_mall", lambda *a: (traces, plans))
    mp.run(mp.build_argparser().parse_args(["--out-dir", str(tmp_path), "--sites", "site1", "--splits", "new-walk", "--models", "knn", "--jobs", "1", "--bootstrap", "50", "--cpu"]))
    choices = json.loads((tmp_path / "choices.json").read_text(encoding="utf-8"))
    study = studies.Study(traces, plans, "site1", 0, choices, jobs=1)
    for i in study.test:                                                     # the other session is never hidden, and this one always is
        assert [study.train[j] for j in np.flatnonzero(study.same_session(i))] == [j for j in study.train if (j >= 20) == (i >= 20)]
    beacons = lambda vocab: sum(a.startswith("beacon:") for a in vocab)
    assert [beacons(study.with_beacons(s)) for s in (1, 0.5, 0)] == [6, 3, 0] and beacons(study.vocab) == 6 and len(study.with_beacons(0)) == len(study.vocab) - 6

    seen, original = [], studies.one_walk
    monkeypatch.setattr(studies, "one_walk", lambda i, t, signals, training, *rest: seen.append((i, [s.name for s in training])) or original(i, t, signals, training, *rest))
    tables = studies.run_studies(traces, plans, "site1", tmp_path, 0, 1)
    others = [names for (i, names), kind in zip(seen, ["other times", "control", "all"] * len(study.test)) if kind == "other times"]
    assert all({int(n[4:]) >= 20 for n in names} == {i < 20} for i, names in zip(study.test, others))
    asked = sum(len(traces[i].waypoints) for i in study.test)
    assert len(tables["floor centre"]) == asked and np.mean(tables["floor centre"][:, 1]) > 8
    assert np.allclose(tables["other times: all"][:, 1], tables["beacons 100 %, all Wi-Fi"][:, 1])      # hiding nothing changes nothing
    assert set(json.loads((tmp_path / "studies" / "names.json").read_text())) == set(tables)
    text = "\n".join(mloc.study_lines({"site1": tables}))
    assert "| survey 25 % | 1 |" in text and "| Covered | 1 | 100% |" in text


def test_a_mall_property_that_decides_the_error_stands_out():
    rng, malls, info = np.random.default_rng(0), {}, {}
    for k in range(24):
        beacons = k + 1.0
        error = np.abs(rng.normal(30 / beacons, 0.1, 60))
        malls[str(k)] = {("new-walk", "m"): np.column_stack([np.arange(60), error])}
        info[str(k)] = {"beacons_heard_per_scan": beacons, **{key: rng.random() for key in ("access_points_per_scan", "wifi_scans_per_minute", "walkable_square_metres", "metres_walked_per_100_square_metres", "walks_per_floor", "floors")}}
    text = "\n".join(mloc.mall_lines(info, malls, "m"))
    beacon_line = next(line for line in text.split("\n") if line.startswith("| Beacons per scan |"))
    assert "-0.9" in beacon_line or "-1.00" in beacon_line
    assert "the rest held fixed | -0.9" in text or "the rest held fixed | -1.00" in text
    assert mloc.typical([1, 2, 3, 4, 5, 6]).startswith("3.50 [") and mloc.signed_rank([-1, -2, -3, -4, -5, -6]) == "0.03"


def test_a_problem_in_one_mall_does_not_end_the_run(tmp_path, monkeypatch, capsys):
    # The first mall has magnetic readings and the second has none. The directions fail in the second.
    turned = [f"{line.split(chr(9))[0]}\tTYPE_MAGNETIC_FIELD\t{20 + k % 40}\t5\t-40\t3" for k, line in enumerate(raw_walk(0).split("\n")) if "TYPE_ROTATION_VECTOR" in line]
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        for mall in ("a", "b"):
            for k in range(24):
                start = int(raw_walk(k).split("startTime:")[1].split("\n")[0]) - int(raw_walk(0).split("startTime:")[1].split("\n")[0])
                extra = "\n".join(str(int(line.split("\t")[0]) + start) + line[line.index("\t"):] for line in turned) if mall == "a" else ""
                z.writestr(f"{mall}/F1/path_data_files/{k}.txt", raw_walk(k) + "\n" + extra)
    real = mloc.test_directions
    monkeypatch.setattr(mloc, "test_directions", lambda traces, plans, site, *rest: real(traces, plans, site, *rest) if site == "a" else 1 / 0)
    out = tmp_path / "o"
    command = ["--data", str(tmp_path / "x.zip"), "--out-dir", str(out), "--jobs", "1"]
    mloc.main(["run", *command, "--models", "knn", "--cpu", "--keep-cache"])
    assert not list(out.glob("malls/*/error.txt")) and "the summary so far could not be made" not in capsys.readouterr().out
    methods = lambda mall: {f.stem.rsplit("_", 1)[1] for f in (out / "malls" / mall / "predictions").glob("scores_new-walk_*.npy")}
    assert "knn+walk+magnetic" in methods("a") and "knn+walk+magnetic" not in methods("b")
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "| new-walk | knn+walk+magnetic | 2 |" in text and "| new-walk | knn+walk | 2 |" in text
    assert "directions not finished (ZeroDivisionError" in " ".join(json.loads((out / "malls" / "b" / "done.json").read_text())["notes"])
    kept = sorted((out / "cache").iterdir())
    mloc.main(["explain", *command, "--method", "knn+walk+magnetic"])
    assert len(kept) == 2 and sorted((out / "cache").iterdir()) == kept


def test_worker_processes_do_not_load_pytorch():
    from joblib import Parallel, delayed

    import walking_filter as wf
    traces, maps = [make_walk(k) for k in range(12)], {"F1": wf.WalkableMap(make_plan())}
    signals = [(np.array([1.0, 9.0]), t.position(np.array([1.0, 9.0])), np.full(2, 5.0), np.ones((2, 1)), np.zeros(2, dtype=bool)) for t in traces]
    cases = [[(i, t, s) for i, (t, s) in enumerate(zip(traces, signals))]]
    error = wf.compare_settings(cases, wf.SETTINGS[:2], 2, maps, ["F1"], wf.USUAL_GAIT, 0, None)
    assert error.shape == (2,) and (error > 0).all()
    loaded = Parallel(n_jobs=2, max_nbytes=None)(delayed(eval)("('walking_filter' in __import__('sys').modules, 'torch' in __import__('sys').modules)") for _ in range(4))
    assert (True, False) in loaded and not any(torch for _, torch in loaded)


def test_figures_are_drawn_from_the_results(tmp_path):
    import paper_figures
    rng, folder = np.random.default_rng(0), tmp_path / "results"
    folder.mkdir()
    with pytest.raises(SystemExit, match="Run mloc_benchmark.py summary first"):
        paper_figures.main(["--results", str(folder)])
    curve = ",".join(f"error_{q}" for q in range(5, 100, 5))
    lines = [f"mall,beacons_heard_per_scan,New walk,Wi-Fi every 30 s,Beacons only,Later visit,{curve}"]
    for k in range(9):
        error = np.sort(rng.exponential(5, 19)).round(2)
        later = "" if k % 2 else 7.5                                         # not every mall was visited again
        lines.append(f"m{k},{k},{error[9]},{error[9] + 1:.2f},{error[9] + 4:.2f},{later}," + ",".join(map(str, error)))
    (folder / "summary_selected_malls.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    paper_figures.main(["--results", str(folder)])
    names = lambda: sorted(f.name for f in (folder / "figures").iterdir())
    assert names() == [f"{n}.{k}" for n in ("1_malls", "2_beacons", "3_errors") for k in ("pdf", "png")]
    (folder / "summary_selected_changes.csv").write_text("change,malls,metres,low,high\nsurvey 50 %,9,1.9,1.6,2.2\nHybrid - k-NN,9,-0.6,-0.8,-0.3\nwithout plan,4,0.1,nan,nan\n", encoding="utf-8")
    (folder / "explain.csv").write_text("mall,split,days_after_last_training_walk,median_error,strong_wifi_known\n" + "".join(
        f"m{k},{split},{10 ** (k + 1)},{error},{0.5 if k else ''}\n" for k in range(3) for split, error in (("first visit again", 3), ("later-visit", 5 * k + 4))), encoding="utf-8")
    paper_figures.main(["--results", str(folder)])
    assert len(names()) == 10 and all(f.stat().st_size > 5000 for f in (folder / "figures").iterdir())
    (folder / "summary_selected_malls.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a table of malls"):
        paper_figures.main(["--results", str(folder)])


def test_the_age_of_the_survey_is_compared_with_the_rise():
    rows = []
    for k in range(10):
        days = [8, 9, 12, 20, 30, 90, 120, 200, 300, 400][k]
        base = {"mall": f"m{k}", "beacons_known": 0.9, "beyond_5m": 0.0}
        rows += [{**base, "split": "first visit again", "median_error": 3.0, "days_after_last_training_walk": 0, "strong_wifi_known": 1.0},
                 {**base, "split": "later-visit", "median_error": 3.0 + days / 50, "days_after_last_training_walk": days, "strong_wifi_known": 1 - days / 500}]
    text = "\n".join(mloc.age_lines(rows))
    assert "| days since the survey | 10 | +1.00" in text and "| strong Wi-Fi still known | 10 | -1.00" in text
    assert "beacons still known" not in text                                 # the same everywhere, so it cannot explain anything
    assert "within 60 days: +0.24 m (5 malls)" in text and "after 60 days or more: +4.00 m (5 malls)" in text
    assert mloc.age_lines(rows[:8]) == []                                    # too few malls


def test_summary_command_also_leaves_out_the_development_malls(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(mloc, "summary", lambda args, quiet=False: seen.append(args.exclude))
    for name in ("some-mall", mloc.DEVELOPMENT[0]):
        (tmp_path / "malls" / name).mkdir(parents=True)
        (tmp_path / "malls" / name / "done.json").write_text("{}")
    mloc.main(["summary", "--out-dir", str(tmp_path)])
    mloc.main(["summary", "--out-dir", str(tmp_path), "--exclude", "some-mall"])
    assert seen == [None, mloc.DEVELOPMENT, ["some-mall"]]

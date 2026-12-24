import csv

import numpy as np
import pytest

pytest.importorskip("torch")

import matched_benchmark as mb  # noqa: E402


# Four reference points, 1 step apart. Points 0-2 have different amplitude patterns over the features.
# Point 3 holds the same packets as point 2 in the opposite order, so only packet order separates those two.
def write_dataset(path, windows=60, ws=5, seed=0):
    rng = np.random.default_rng(seed)
    ramp = np.linspace(-1, 1, ws)[:, None] * rng.normal(size=90)
    pattern = rng.normal(size=(3, 90))
    X, rp, rec, test = [], [], [], []
    for c in range(4):
        w = pattern[min(c, 2)] + (ramp if c == 2 else -ramp if c == 3 else 0 * ramp) + rng.normal(0, 0.05, (windows, ws, 90))
        X.append(w.reshape(-1, 90)); rp.append(np.full(windows * ws, c)); rec.append(np.full(windows * ws, c))
        test.append(np.arange(windows * ws) >= int(windows * 0.8) * ws)
    X, rp, rec, test = map(np.concatenate, (X, rp, rec, test))
    coords = np.array([[c, float(c), 0.0] for c in range(4)])
    np.savez(path, X_train=X[~test].astype(np.float32), X_test=X[test].astype(np.float32), y_train=coords[rp[~test], 1:],
             y_test=coords[rp[test], 1:], rp_train=rp[~test], rp_test=rp[test], rec_train=rec[~test], rec_test=rec[test],
             rp_coords=coords, coord_unit="grid")
    return path


def make_args(tmp_path, *extra):
    return mb.build_argparser().parse_args([
        "--processed", str(tmp_path / "d.npz"), "--out-dir", str(tmp_path / "out"), "--window-size", "5",
        "--rf-trees", "20", "--bootstrap", "200", "--jobs", "1", "--cpu", *extra,
    ])


def test_shuffling_keeps_each_windows_packets_and_padding():
    X = np.arange(1, 13, dtype=float).reshape(2, 6, 1)
    X[1, 4:] = 0
    S = mb.shuffle_packets(X, np.array([6, 4]), seed=1)
    assert sorted(S[0].ravel()) == sorted(X[0].ravel()) and S[0].ravel().tolist() != X[0].ravel().tolist()
    assert sorted(S[1, :4].ravel()) == sorted(X[1, :4].ravel()) and (S[1, 4:] == 0).all()


def test_interval_is_wider_when_windows_repeat_within_a_point():
    rng = np.random.default_rng(0)
    values = np.repeat(rng.random(20), 50)                       # 20 points, 50 identical windows each
    _, low, high = mb.PointBootstrap(np.repeat(np.arange(20), 50), 2000).interval(values)
    _, low_w, high_w = mb.PointBootstrap(np.arange(1000), 2000).interval(values)
    assert (high - low) > 4 * (high_w - low_w)


def test_all_models_run_resume_and_report(tmp_path):
    write_dataset(tmp_path / "d.npz")
    args = make_args(tmp_path, "--seeds", "0", "1", "--epochs", "2", "--order-test")
    rows = {r["model"]: r for r in mb.run(args)}
    assert set(rows) == {"knn", "rf", "svm"} | {f"{m}{s}" for m in mb.NEURAL for s in ("", "_shuffled_test", "_shuffled_both")}
    assert rows["knn"]["seeds"] == 1 and rows["cnn"]["seeds"] == 2
    # Classical models cannot use order: points 2 and 3 look alike, so about a quarter of windows are wrong,
    # always by one step and to the nearest point.
    for name in ("knn", "rf", "svm"):
        assert 0.6 < rows[name]["accuracy"] < 0.95
        assert rows[name]["error_when_wrong"] == pytest.approx(1.0) and rows[name]["wrong_to_nearest_point"] == 1.0
    text = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "grid units" in text and "do not cover a new session" in text
    # A second call reuses every finished run.
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "out" / "predictions").iterdir()}
    mb.run(args)
    assert before == {p: p.stat().st_mtime_ns for p in (tmp_path / "out" / "predictions").iterdir()}
    with pytest.raises(SystemExit, match="other settings"):
        mb.run(make_args(tmp_path, "--epochs", "3"))
    write_dataset(tmp_path / "d.npz", seed=1)                # other data under the same name
    with pytest.raises(SystemExit, match="other data"):
        mb.run(args)


def test_order_test_detects_a_dataset_that_needs_order(tmp_path):
    write_dataset(tmp_path / "d.npz", windows=150)
    mb.run(make_args(tmp_path, "--models", *mb.NEURAL, "--seeds", "0", "--epochs", "15", "--order-test"))
    with open(tmp_path / "out" / "summary.csv", encoding="utf-8") as f:
        acc = {r["model"]: float(r["accuracy"]) for r in csv.DictReader(f)}
    # Without packet order, points 2 and 3 cannot be separated, so about 0.75 is the most to expect. The
    # limits leave room for small differences between machines.
    for model in mb.NEURAL:
        assert acc[model] > 0.9
        assert acc[f"{model}_shuffled_test"] < 0.85 and acc[f"{model}_shuffled_both"] < 0.85


# The signal changes in the last tenth of each training recording and stays changed in the test part. Only a
# model that trains on those packets can recognise the test windows.
def test_no_val_classical_leaves_out_the_validation_packets(tmp_path):
    rng = np.random.default_rng(0)
    pattern, late = rng.normal(size=(4, 90)), rng.normal(size=(4, 90))
    n, rp = 200, np.repeat(np.arange(4), 200)
    is_late = np.tile(np.arange(n) >= 180, 4)
    X = np.where(is_late[:, None], late[rp], pattern[rp]) + rng.normal(0, 0.05, (4 * n, 90))
    rp_t = np.repeat(np.arange(4), 50)
    coords = np.array([[c, float(c), 0.0] for c in range(4)])
    np.savez(tmp_path / "d.npz", X_train=X.astype(np.float32), X_test=(late[rp_t] + rng.normal(0, 0.05, (200, 90))).astype(np.float32),
             y_train=coords[rp, 1:], y_test=coords[rp_t, 1:], rp_train=rp, rp_test=rp_t, rec_train=rp, rec_test=rp_t, rp_coords=coords, coord_unit="grid")
    first = {r["model"]: r for r in mb.run(make_args(tmp_path, "--models", "knn", "svm"))}
    assert set(first) == {"knn", "svm"}
    # Adding the option to a finished benchmark keeps its results and adds the new ones.
    rows = {r["model"]: r for r in mb.run(make_args(tmp_path, "--models", "knn", "svm", "--no-val-classical"))}
    assert set(rows) == {"knn", "svm", "knn_no_val", "svm_no_val"}
    assert rows["knn"]["accuracy"] == first["knn"]["accuracy"] == 1.0
    assert rows["knn_no_val"]["accuracy"] < 1.0

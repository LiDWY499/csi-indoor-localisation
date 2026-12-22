import numpy as np
import pytest

pytest.importorskip("torch")

import held_out_points as hp  # noqa: E402


# A 7 x 7 grid, one recording per point. "smooth" signals change gradually across the room, so a missing
# point can be worked out from its neighbours. "random" signals identify each point but say nothing about
# where it is, as if every recording only carried its own marks.
def write_dataset(path, kind, side=7, ws=5, train=12, test=4, seed=0):
    rng = np.random.default_rng(seed)
    grid = np.array([(x, y) for x in range(side) for y in range(side)], dtype=float)
    if kind == "smooth":
        freq, phase = rng.normal(0, 0.35, (2, 90)), rng.uniform(0, 2 * np.pi, 90)
        signal = np.sin(grid @ freq + phase)
    else:
        signal = rng.normal(0, 0.7, (len(grid), 90))
    make = lambda n: (np.repeat(signal, n * ws, axis=0) + rng.normal(0, 0.05, (len(grid) * n * ws, 90))).astype(np.float32)
    ids = lambda n: np.repeat(np.arange(len(grid)), n * ws)
    np.savez(path, X_train=make(train), X_test=make(test), y_train=grid[ids(train)], y_test=grid[ids(test)], rp_train=ids(train),
             rp_test=ids(test), rec_train=ids(train), rec_test=ids(test), rp_coords=np.column_stack([np.arange(len(grid)), grid]), coord_unit="grid")


def run(tmp_path, kind, *extra):
    write_dataset(tmp_path / f"{kind}.npz", kind)
    args = hp.build_argparser().parse_args([
        "--processed", str(tmp_path / f"{kind}.npz"), "--out-dir", str(tmp_path / kind), "--window-size", "5",
        "--rf-trees", "30", "--bootstrap", "500", "--jobs", "1", "--cpu", *extra])
    return args, {r["method"]: r for r in hp.run(args)}


def test_folds_hold_out_every_point_once_and_never_overlap():
    folds = hp.make_folds(np.arange(53), 5, 0.1, seed=0)
    assert sorted(np.concatenate([t for t, _, _ in folds])) == list(range(53))
    for test, val, train in folds:
        assert len(val) and sorted(np.concatenate([test, val, train])) == list(range(53))


def test_best_constant_beats_the_mean_on_skewed_points():
    pts = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [20, 20]], dtype=float)
    cost = lambda c: np.linalg.norm(pts - c, axis=1).mean()
    assert cost(hp.best_constant(pts)) < cost(pts.mean(axis=0))


def test_smooth_signals_let_models_place_unseen_points(tmp_path):
    _, rows = run(tmp_path, "smooth", "--folds", "2", "--epochs", "15", "--methods", "knn", "rf", "cnn_class", "tcn_coord", "transformer_class")
    for name in ("knn", "rf", "tcn_coord", "transformer_class"):
        assert rows[name]["minus_constant_high"] < 0, name
    assert rows["knn"]["held_out_error"] < 0.6 * rows["constant"]["held_out_error"]
    text = (tmp_path / "smooth" / "summary.md").read_text(encoding="utf-8")
    assert "p = 0.001" in text and "grid units" in text


def test_recognising_recordings_is_not_enough(tmp_path):
    args, rows = run(tmp_path, "random", "--folds", "2", "--epochs", "30", "--methods", "knn", "rf", "tcn_coord", "tcn_class")
    assert rows["tcn_class_last_epoch"]["known_point_error"] < 0.5  # recognises known recordings
    for name in ("knn", "rf", "tcn_coord", "tcn_coord_last_epoch", "tcn_class", "tcn_class_last_epoch"):
        assert rows[name]["minus_constant_high"] > 0, name          # but cannot place new ones
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "random" / "predictions").iterdir()}
    hp.run(args)                                                    # a second call reuses finished folds
    assert before == {p: p.stat().st_mtime_ns for p in (tmp_path / "random" / "predictions").iterdir()}

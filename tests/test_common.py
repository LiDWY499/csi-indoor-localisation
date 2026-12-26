import numpy as np
import pytest

from csi_common import (
    UNIT_GRID, apply_minmax, build_windows, fit_minmax, load_processed, localisation_metrics,
    posteriors_to_xy, split_train_val,
)


# ---------------------------------------------------------------- scaling

def test_neg_inf_does_not_turn_a_feature_into_nan():
    X = np.array([[1.0, 2.0], [-np.inf, 4.0], [3.0, 6.0]], dtype=np.float32)
    stats = fit_minmax(X)
    out = apply_minmax(X, stats)
    assert np.isfinite(out).all()
    # The finite values span the full range and -inf maps to the feature minimum.
    assert out[:, 0].tolist() == [0.0, 0.0, 1.0]
    assert out[:, 1].tolist() == [0.0, 0.5, 1.0]


def test_nan_and_pos_inf_map_to_min_and_max():
    X_train = np.array([[0.0], [10.0]], dtype=np.float32)
    stats = fit_minmax(X_train)
    out = apply_minmax(np.array([[np.nan], [np.inf], [5.0]], dtype=np.float32), stats)
    assert out[:, 0].tolist() == [0.0, 1.0, 0.5]


def test_all_nonfinite_and_constant_features_stay_finite():
    X = np.array([[-np.inf, 3.0], [-np.inf, 3.0]], dtype=np.float32)
    stats = fit_minmax(X)
    assert np.isfinite(stats["min"]).all() and (stats["scale"] > 0).all()
    out = apply_minmax(np.array([[1.0, 4.0]], dtype=np.float32), stats)
    assert np.isfinite(out).all()
    # Constant feature: scale 1, so an unseen test value moves by its raw difference only.
    assert out[0, 1] == pytest.approx(1.0)


def test_scaling_uses_training_statistics_only():
    stats = fit_minmax(np.array([[0.0], [2.0]], dtype=np.float32))
    assert apply_minmax(np.array([[4.0]], dtype=np.float32), stats)[0, 0] == pytest.approx(2.0)


# ---------------------------------------------------------------- windows

def test_windows_never_cross_recordings_and_pad_short_tails():
    # One RP, two recordings of 5 and 3 packets. Packet value = its index.
    X = np.arange(8, dtype=np.float32)[:, None].repeat(2, axis=1)
    rp = np.zeros(8, dtype=np.int64)
    rec = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    y = np.zeros((8, 2), dtype=np.float32)
    Xw, labels, _, recs, lengths = build_windows(X, rp, y, window_size=4, rec=rec)
    assert lengths.tolist() == [4, 1, 3]
    assert recs.tolist() == [0, 0, 1]
    assert Xw[1, :, 0].tolist() == [4, 0, 0, 0]       # zero padding after the real packet
    assert Xw[2, :3, 0].tolist() == [5, 6, 7]          # second recording starts its own window
    assert (labels == 0).all()


def test_windows_without_recording_ids_group_by_rp():
    X = np.ones((6, 3), dtype=np.float32)
    rp = np.array([0, 0, 0, 1, 1, 1])
    _, labels, _, _, lengths = build_windows(X, rp, np.zeros((6, 2), np.float32), window_size=2)
    assert labels.tolist() == [0, 0, 1, 1]
    assert lengths.tolist() == [2, 1, 2, 1]


# ---------------------------------------------------------------- validation split

def _windows_two_recordings():
    labels = np.repeat([0, 0, 1], 10)        # class 0 has two recordings, class 1 one
    recs = np.repeat([0, 1, 2], 10)
    return labels, recs


def test_block_split_takes_the_last_windows_of_each_recording():
    labels, recs = _windows_two_recordings()
    tr, va = split_train_val(labels, recs, val_ratio=0.2, mode="block")
    assert sorted(va.tolist()) == [8, 9, 18, 19, 28, 29]
    assert set(tr) | set(va) == set(range(30)) and not set(tr) & set(va)
    for r in np.unique(recs):
        assert max(i for i in tr if recs[i] == r) < min(i for i in va if recs[i] == r)


def test_random_split_is_per_class_and_reproducible():
    labels, recs = _windows_two_recordings()
    tr1, va1 = split_train_val(labels, recs, val_ratio=0.2, mode="random", seed=1)
    tr2, va2 = split_train_val(labels, recs, val_ratio=0.2, mode="random", seed=1)
    assert va1.tolist() == va2.tolist() and tr1.tolist() == tr2.tolist()
    assert np.bincount(labels[va1]).tolist() == [4, 2]
    assert not set(tr1) & set(va1)


def test_single_window_group_goes_to_training():
    tr, va = split_train_val(np.array([0, 1, 1]), np.array([0, 1, 1]), 0.5, mode="block")
    assert 0 in tr and 0 not in va


def test_unknown_split_mode_is_rejected():
    with pytest.raises(ValueError):
        split_train_val(np.zeros(4, int), np.zeros(4, int), 0.25, mode="time")


# ---------------------------------------------------------------- predictions and units

def test_posteriors_to_xy_argmax_and_weighted_top_k():
    coords = {10: np.array([0.0, 0.0]), 20: np.array([2.0, 0.0]), 30: np.array([0.0, 4.0])}
    probs = np.array([[0.6, 0.3, 0.1]])
    xy, rp, top = posteriors_to_xy(probs, [10, 20, 30], coords, "argmax")
    assert xy[0].tolist() == [0.0, 0.0] and rp[0] == 10 and top[0] == pytest.approx(0.6)
    xy, _, _ = posteriors_to_xy(probs, [10, 20, 30], coords, "weighted", top_k=2)
    assert xy[0] == pytest.approx([2.0 * 0.3 / 0.9, 0.0])


def test_metric_names_carry_the_coordinate_unit():
    m = localisation_metrics(np.zeros((2, 2)), np.array([[3.0, 4.0], [0.0, 0.0]]), UNIT_GRID)
    assert m["coord_unit"] == "grid"
    assert m["mean_error_grid"] == pytest.approx(2.5)
    assert m["within_1grid"] == pytest.approx(0.5)
    assert not any(k.endswith("_m") for k in m)


def _write_npz(path, **extra):
    X = np.zeros((4, 90), np.float32)
    np.savez(
        path, X_train=X, y_train=np.zeros((4, 2)), rp_train=np.zeros(4), X_test=X,
        y_test=np.zeros((4, 2)), rp_test=np.zeros(4), rp_coords=np.array([[0, 0.0, 0.0]]), **extra,
    )


def test_old_processed_files_are_labelled_grid_and_fall_back_to_rp_recordings(tmp_path, capsys):
    _write_npz(tmp_path / "old.npz")
    d = load_processed(tmp_path / "old.npz")
    assert d["coord_unit"] == UNIT_GRID
    assert d["rec_train"].tolist() == d["rp_train"].tolist()
    assert "predates coordinate units" in capsys.readouterr().out


def test_processed_files_with_nan_are_refused(tmp_path):
    X = np.zeros((4, 90), np.float32)
    X[0, 0] = np.nan
    np.savez(
        tmp_path / "bad.npz", X_train=X, y_train=np.zeros((4, 2)), rp_train=np.zeros(4), X_test=X,
        y_test=np.zeros((4, 2)), rp_test=np.zeros(4), rp_coords=np.array([[0, 0.0, 0.0]]), coord_unit="m",
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_processed(tmp_path / "bad.npz")


# ---------------------------------------------------------------- DeepFi-style score, data fingerprint

def test_deepfi_score_prefers_the_point_that_reconstructs_best():
    pytest.importorskip("torch")
    import deepfi_pipeline
    rng = np.random.default_rng(0)
    good = rng.normal(0.10, 0.01, 10)      # small errors that barely vary
    bad = rng.uniform(0.5, 9.0, 10)        # large errors that vary a lot
    scores = deepfi_pipeline.window_likelihoods(np.stack([good, bad]), lambda_sigma=1.0)
    assert scores[0] > scores[1]
    assert deepfi_pipeline.window_likelihoods(np.array([[0.1], [0.9]]), 1.0).argmax() == 0      # one packet is enough
    assert np.allclose(deepfi_pipeline.window_likelihoods(1000 * np.stack([good, bad]), 1.0), scores)


def test_fingerprint_changes_with_the_data():
    from csi_common import data_fingerprint
    d = {"X_train": np.zeros((4, 3), dtype=np.float32), "rp_train": np.arange(4), "X_test": np.ones((2, 3), dtype=np.float32), "rp_test": np.arange(2)}
    first = data_fingerprint(d)
    assert data_fingerprint({k: v.copy() for k, v in d.items()}) == first
    d["X_test"][0, 0] = 2
    assert data_fingerprint(d) != first

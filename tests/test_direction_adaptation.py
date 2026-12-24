import argparse
import csv

import numpy as np
import pytest

pytest.importorskip("torch")

import direction_adaptation as da  # noqa: E402


# Synthetic cross-direction data: 3 distances; the target direction is the source fingerprint
# under a per-feature scale and offset shared by all classes, so standardising each domain undoes it.
def write_shifted(path, n=200, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 1, size=(3, 90))
    scale, offset = rng.uniform(0.3, 0.6, 90), rng.uniform(1.0, 2.0, 90)
    X_tr, X_te, rp_tr, rp_te, rec_tr, rec_te = [], [], [], [], [], []
    for c in range(3):
        X_tr.append(base[c] + rng.normal(0, 0.05, (n, 90)))
        X_te.append(scale * base[c] + offset + rng.normal(0, 0.05 * 0.45, (n, 90)))
        rp_tr.append(np.full(n, c)); rp_te.append(np.full(n, c))
        rec_tr.append(np.full(n, c)); rec_te.append(np.full(n, 3 + c))
    coords = np.array([[c, c + 1.0, 0.0] for c in range(3)])
    rp_tr, rp_te = np.concatenate(rp_tr), np.concatenate(rp_te)
    np.savez(
        path,
        X_train=np.concatenate(X_tr).astype(np.float32), X_test=np.concatenate(X_te).astype(np.float32),
        y_train=coords[rp_tr, 1:], y_test=coords[rp_te, 1:], rp_train=rp_tr, rp_test=rp_te,
        rec_train=np.concatenate(rec_tr), rec_test=np.concatenate(rec_te), rp_coords=coords, coord_unit="m",
    )
    return path


def test_target_split_keeps_the_pool_before_the_evaluation_part():
    rec = np.repeat([4, 7], 10)
    pool, held = da.split_target(rec, 0.3)
    assert pool.tolist() == [0, 1, 2, 10, 11, 12]
    assert held.tolist() == list(range(3, 10)) + list(range(13, 20))
    with pytest.raises(ValueError):
        da.split_target(rec, 1.0)


def test_standardise_uses_pool_statistics_for_evaluation():
    rng = np.random.default_rng(0)
    Xs, Xp = rng.normal(5, 2, (500, 4)), rng.normal(-3, 0.5, (500, 4))
    _, Xp2, Xe2 = da.align_standardise(Xs, Xp, Xp[:10])
    np.testing.assert_allclose(Xp2.mean(0), 0, atol=1e-9)
    np.testing.assert_allclose(Xe2, Xp2[:10])


def test_coral_matches_source_covariance_to_target():
    rng = np.random.default_rng(1)
    Xs = rng.normal(size=(4000, 3)) @ np.array([[2, 0, 0], [1, 1, 0], [0, 0, 0.5]])
    Xp = rng.normal(size=(4000, 3)) @ np.array([[1, 0.5, 0], [0, 2, 0], [0, 0, 1]])
    Xs2, Xp2, _ = da.align_coral(Xs, Xp, Xp, eps=1e-6)
    np.testing.assert_allclose(np.cov(Xs2, rowvar=False), np.cov(Xp2, rowvar=False), atol=0.05)


def test_adabn_takes_its_statistics_from_the_whole_pool():
    import torch
    # The pool arrives one class after another, and the classes differ in level.
    rng, y = np.random.default_rng(0), np.repeat(np.arange(5), 400)
    X = (rng.normal(0, 0.2, (2000, 4, 6)) + y[:, None, None]).astype(np.float32)
    pool = da.Windows(X=X, y=y, xy=np.zeros((2000, 2)), rec=y, lengths=np.full(2000, 4))
    settings = da.TrainSettings(epochs=1, batch_size=256, lr=1e-3, weight_decay=0.0, val_ratio=0.1, seed=0, device=torch.device("cpu"))
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.BatchNorm1d(24))
    adapted = da.adapt_batchnorm(model, pool, settings)[1]
    flat = X.reshape(2000, -1)
    assert np.allclose(adapted.running_mean.numpy(), flat.mean(axis=0), atol=0.05)
    assert np.allclose(adapted.running_var.numpy(), flat.var(axis=0), rtol=0.1)      # about 2.04; batches of one class give 0.04
    assert float(model[1].running_var.mean()) == 1.0                                 # the source model is left as it was


def test_first_k_per_class_takes_the_earliest_windows():
    w = da.Windows(np.zeros((6, 2, 1)), np.array([0, 1, 0, 1, 0, 1]), np.zeros((6, 2)), np.zeros(6), np.ones(6))
    assert sorted(da.first_k_per_class(w, 2).tolist()) == [0, 1, 2, 3]


def test_chance_level():
    w = da.Windows(np.zeros((3, 1, 1)), np.array([0, 1, 2]), np.array([[1.0, 0], [2.0, 0], [3.0, 0]]), np.zeros(3), np.ones(3))
    coords = {0: np.array([1.0, 0]), 1: np.array([2.0, 0]), 2: np.array([3.0, 0])}
    ch = da.chance_level(w, [0, 1, 2], coords)
    assert ch["accuracy"] == pytest.approx(1 / 3)
    assert ch["mean_error"] == pytest.approx((1 + 2 / 3 + 1) / 3)
    assert ch["constant_mean_error"] == pytest.approx(2 / 3)      # always 2 m


@pytest.mark.parametrize("model", ["cnn", "tcn", "transformer"])
def test_every_method_runs_and_writes_results(tmp_path, model):
    processed = write_shifted(tmp_path / "p.npz")
    args = da.build_argparser().parse_args([
        "--processed", str(processed), "--out-dir", str(tmp_path / "out"), "--model", model,
        "--seeds", "0", "1", "--epochs", "2", "--batch-size", "32", "--shots", "2",
        "--finetune-epochs", "2", "--window-size", "5", "--with-knn", "--cpu",
    ])
    rows = da.run(args)
    methods = {r["method"] for r in rows}
    expected = {"source_only", "standardise", "coral", "dann", "fewshot_k2", "oracle",
                "knn_source_only", "knn_standardise", "knn_coral", "knn_oracle"}
    if model != "transformer":
        expected.add("adabn")          # the Transformer has no BatchNorm
    assert methods == expected
    with open(tmp_path / "out" / "summary.csv", encoding="utf-8") as f:
        summary = {r["method"]: r for r in csv.DictReader(f)}
    assert summary["source_only"]["runs"] == "2" and summary["knn_oracle"]["runs"] == "1"
    assert "chance" in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    # Every method is scored on the same evaluation windows: 3 recordings x 100 packets / 5.
    cfg = (tmp_path / "out" / "config.json").read_text(encoding="utf-8")
    assert '"eval_windows": 60' in cfg


def test_standardising_each_direction_undoes_an_affine_shift(tmp_path):
    processed = write_shifted(tmp_path / "p.npz")
    args = da.build_argparser().parse_args([
        "--processed", str(processed), "--out-dir", str(tmp_path / "out"), "--methods", "standardise",
        "--seeds", "0", "--epochs", "1", "--window-size", "5", "--with-knn", "--cpu",
    ])
    acc = {r["method"]: r["accuracy"] for r in da.run(args)}
    assert acc["knn_standardise"] == pytest.approx(1.0)
    assert acc["knn_oracle"] == pytest.approx(1.0)
    assert acc["knn_source_only"] < 0.9


def test_mixed_direction_files_are_refused(tmp_path):
    path = write_shifted(tmp_path / "p.npz")
    d = dict(np.load(path))
    d["rp_test"] = d["rp_test"] + 5
    d["rp_coords"] = np.concatenate([d["rp_coords"], d["rp_coords"] + [5, 0, 0]])
    np.savez(path, **d)
    args = argparse.Namespace(processed=str(path), out_dir=str(tmp_path / "o"))
    with pytest.raises(ValueError, match="cross-direction"):
        da.run(args)


def test_equal_validation_accuracy_is_split_by_loss(monkeypatch):
    import torch
    losses, epoch = [0.5, 0.1, 0.3], []

    # Training stamps the epoch number on the weights; validation accuracy is always perfect.
    def fake_epoch(model, loader, criterion, device, optimizer=None, grad_clip=0.0):
        if optimizer is not None:
            epoch.append(1)
            torch.nn.init.constant_(model.weight, len(epoch))
            return 0.0, 1.0
        return losses[len(epoch) - 1], 1.0

    monkeypatch.setattr(da, "run_epoch", fake_epoch)
    w = da.Windows(np.zeros((8, 1), np.float32), np.repeat([0, 1], 4), np.zeros((8, 2)), np.repeat([0, 1], 4), np.ones(8))
    s = da.TrainSettings(3, 4, 1e-3, 0.0, 0.25, 0, torch.device("cpu"))
    assert da.train_supervised(torch.nn.Linear(1, 2), w, s).weight.unique().tolist() == [2.0]

import json

import numpy as np
import pytest
import scipy.io as sio

import angle_estimation as ae
import figshare_intel5300_prepare as fig

OFFSETS = np.array([0.0, 1.1, -2.0])     # phase added by each receive chain


# Line-of-sight CSI with what the hardware adds: a random phase and timing slope per packet, a constant
# phase per antenna, and noise. The antenna phase follows the textbook array equation written out here
# rather than taken from the code under test.
def simulate(angle_deg, n=400, order=1, offsets=OFFSETS, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    antenna = np.array([m * np.pi * np.sin(np.radians(angle_deg)) * order for m in range(3)]) + offsets
    common = rng.uniform(-np.pi, np.pi, (n, 1, 1)) + rng.uniform(-0.3, 0.3, (n, 1, 1)) * np.arange(30)
    H = np.exp(1j * (antenna[None, :, None] + common))
    return H + noise * (rng.normal(size=H.shape) + 1j * rng.normal(size=H.shape))


def write_dataset(folder, **kw):
    folder.mkdir()
    for i, (label, angle) in enumerate((("30deg", 30), ("minus60deg", -60))):
        for d in range(1, 6):
            H = simulate(angle, seed=10 * i + d, **kw)
            sio.savemat(folder / f"loc_{label}_{d}m.mat", {"csi_complex_data": np.transpose(H, (1, 2, 0))})
    return folder


@pytest.mark.parametrize("order", [1, -1])
def test_calibrating_at_one_direction_finds_the_other(tmp_path, order):
    args = ae.build_argparser().parse_args([
        "--data-dir", str(write_dataset(tmp_path / "d", order=order)), "--out-dir", str(tmp_path / "o"), "--window-size", "50",
    ])
    rows = ae.run(args)
    target = lambda o: [r for r in rows if r["method"] == f"calibrated_order{o:+d}" and r["part"] == "target"]
    assert len(target(order)) == 10                                    # 5 distances, both ways round
    assert max(r["mean_abs_error_deg"] for r in target(order)) < 5
    assert min(r["mean_abs_error_deg"] for r in target(-order)) > 20   # the wrong order is clearly wrong
    # Either order fits the calibration direction, which is why it cannot be chosen there.
    matched = [r for r in rows if r["method"].startswith("calibrated") and r["part"] == "source_later_half"]
    assert max(r["mean_abs_error_deg"] for r in matched) < 5
    assert "Do not pick one" in (tmp_path / "o" / "summary.md").read_text(encoding="utf-8")
    assert len(json.loads((tmp_path / "o" / "config.json").read_text(encoding="utf-8"))["diagnostics"]) == 2


def test_uncalibrated_order_is_chosen_on_source_data_only():
    recs = [{"angle": a, "distance": 1.0, "R": ae.window_correlations(simulate(a, order=-1, offsets=np.zeros(3)), 50)}
            for a in (30.0, -60.0)]
    rows, diag = ae.run_direction(recs, 30.0, 0.5)
    assert diag["uncalibrated_order_from_source"] == -1
    assert next(r for r in rows if r["method"] == "uncalibrated" and r["part"] == "target")["mean_abs_error_deg"] < 5


def test_antenna_phase_features_ignore_packet_phase_and_timing_errors():
    a = fig.csi_features(simulate(20, n=5, noise=0, seed=1), ["antenna-phase"])
    b = fig.csi_features(simulate(20, n=5, noise=0, seed=2), ["antenna-phase"])
    assert a.shape == (5, 120)
    np.testing.assert_allclose(a, b, atol=1e-5)
    assert np.abs(a - fig.csi_features(simulate(-40, n=5, noise=0), ["antenna-phase"])).max() > 0.5


def test_subcarrier_phase_features_ignore_direction_but_not_timing():
    H = simulate(20, n=5, noise=0, seed=1)
    a = fig.csi_features(H, ["subcarrier-phase"])
    assert a.shape == (5, 174)
    np.testing.assert_allclose(a, fig.csi_features(simulate(-40, n=5, noise=0, seed=1), ["subcarrier-phase"]), atol=1e-5)
    late = H * np.exp(1j * 0.5 * np.arange(30))
    assert np.abs(a - fig.csi_features(late, ["subcarrier-phase"])).max() > 0.1


def test_phase_features_need_complex_csi():
    with pytest.raises(ValueError, match="complex"):
        fig.csi_features(np.ones((2, 3, 30)), ["antenna-phase"])


def test_phase_features_reach_the_adaptation_experiment(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import direction_adaptation as da
    data = write_dataset(tmp_path / "d")
    monkeypatch.setattr("sys.argv", ["prepare", "--data-dir", str(data), "--out-dir", str(tmp_path / "p"),
                                     "--mode", "train30-testminus60", "--features", *fig.FEATURE_KINDS])
    fig.main()
    for model in ("cnn", "tcn", "transformer"):
        da.run(da.build_argparser().parse_args([
            "--processed", str(tmp_path / "p" / "processed_dataset.npz"), "--out-dir", str(tmp_path / model),
            "--model", model, "--methods", "source_only", "--seeds", "0", "--epochs", "1", "--cpu",
        ]))
        cfg = json.loads((tmp_path / model / "config.json").read_text(encoding="utf-8"))
        assert cfg["num_features"] == 90 + 120 + 174 and cfg["features"] == fig.FEATURE_KINDS
        assert cfg["chance"]["mean_error"] == pytest.approx(1.6)
        assert cfg["chance"]["constant_mean_error"] == pytest.approx(1.2)

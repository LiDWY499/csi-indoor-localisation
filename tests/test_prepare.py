import argparse
import sys

import h5py
import numpy as np
import pytest
import scipy.io as sio

import convert_qiang_dataset
import deepfi_pipeline
import figshare_intel5300_prepare as fig
from csi_common import load_processed


# ---------------------------------------------------------------- Figshare v7.3 files

# A MATLAB v7.3 file is HDF5 with a 512-byte MATLAB header in front. scipy.io.loadmat reads
# that header and refuses the file, which is what sends the loader to h5py.
def write_v73_mat(path, csi_3x30xn: np.ndarray) -> None:
    with h5py.File(path, "w", userblock_size=512) as f:
        # MATLAB stores arrays column-major, so h5py sees the axes reversed: N x 30 x 3.
        rev = np.transpose(csi_3x30xn, (2, 1, 0))
        rec = np.empty(rev.shape, dtype=[("real", "<f8"), ("imag", "<f8")])
        rec["real"], rec["imag"] = rev.real, rev.imag
        f.create_dataset("csi_complex_data", data=rec)
    header = b"MATLAB 7.3 MAT-file, synthetic test file".ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02IM"
    with open(path, "r+b") as f:
        f.write(header)


def _complex_csi(n, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(3, 30, n)) + 1j * rng.normal(size=(3, 30, n))


def test_v73_and_v5_files_give_identical_amplitudes(tmp_path):
    csi = _complex_csi(12, seed=0)
    v5, v73 = tmp_path / "v5", tmp_path / "v73"
    v5.mkdir(); v73.mkdir()
    sio.savemat(v5 / "loc_30deg_1m.mat", {"csi_complex_data": csi})
    write_v73_mat(v73 / "loc_30deg_1m.mat", csi)

    with pytest.raises(NotImplementedError):
        sio.loadmat(v73 / "loc_30deg_1m.mat")      # the synthetic file really is "v7.3"

    a = fig.load_conditions(v5)[0].X
    b = fig.load_conditions(v73)[0].X
    assert a.shape == (12, 90)
    np.testing.assert_allclose(a, b, rtol=1e-6)
    # Feature order: antenna-major, so feature 0..29 are antenna 0's subcarriers.
    np.testing.assert_allclose(a[3, :30], np.abs(csi[0, :, 3]), rtol=1e-6)


def test_v73_reads_only_the_requested_packets(tmp_path):
    write_v73_mat(tmp_path / "loc_minus60deg_2m.mat", _complex_csi(20, seed=1))
    c = fig.load_conditions(tmp_path, max_packets_per_condition=7)[0]
    assert c.X.shape == (7, 90) and c.angle_deg == -60.0 and c.distance_m == 2.0


def _conditions(tmp_path, n=30):
    for i, angle in enumerate(["30deg", "minus60deg"]):
        for d in (1, 2):
            write_v73_mat(tmp_path / f"loc_{angle}_{d}m.mat", _complex_csi(n, seed=10 * i + d))
    return fig.load_conditions(tmp_path)


@pytest.mark.parametrize("mode", ["mixed-coordinate", "mixed-distance", "train30-testminus60", "trainminus60-test30"])
def test_figshare_modes_produce_finite_scaled_data(tmp_path, mode):
    b = fig.build_processed(_conditions(tmp_path), mode, train_ratio=0.8)
    assert np.isfinite(b["X_train"]).all() and np.isfinite(b["X_test"]).all()
    assert b["X_train"].min() == pytest.approx(0.0) and b["X_train"].max() == pytest.approx(1.0)
    assert len(b["rec_train"]) == len(b["X_train"]) and len(b["rec_test"]) == len(b["X_test"])


def test_cross_direction_split_keeps_angles_apart(tmp_path):
    conds = _conditions(tmp_path)
    b = fig.build_processed(conds, "train30-testminus60", train_ratio=0.8)
    angle_of_rec = {i: c.angle_deg for i, c in enumerate(conds)}
    assert {angle_of_rec[r] for r in np.unique(b["rec_train"])} == {30.0}
    assert {angle_of_rec[r] for r in np.unique(b["rec_test"])} == {-60.0}
    # Labels are distance only, so train and test share the same classes.
    assert set(b["rp_train"]) == set(b["rp_test"]) == {0, 1}


def test_mixed_modes_test_on_the_later_part_of_each_recording(tmp_path):
    b = fig.build_processed(_conditions(tmp_path, n=10), "mixed-coordinate", train_ratio=0.8)
    assert np.bincount(b["rec_train"]).tolist() == [8, 8, 8, 8]
    assert np.bincount(b["rec_test"]).tolist() == [2, 2, 2, 2]


def test_export_raw_refuses_a_non_empty_folder(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        fig.export_raw_layout([], tmp_path / "out")
    assert (tmp_path / "out" / "keep.txt").exists()


# ---------------------------------------------------------------- Qiang converter

def _run_converter(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["convert_qiang_dataset.py", *argv])
    convert_qiang_dataset.main()


def test_csv_without_a_header_keeps_every_packet(tmp_path):
    X = np.random.default_rng(0).random((25, 90)).astype(np.float32)
    np.savetxt(tmp_path / "plain.csv", X, delimiter=",")
    assert np.allclose(deepfi_pipeline.load_from_csv(tmp_path / "plain.csv"), X, atol=1e-6)
    header = ",".join(["rp"] + [f"f{i}" for i in range(90)])
    np.savetxt(tmp_path / "named.csv", np.column_stack([np.zeros(25), X]), delimiter=",", header=header, comments="")
    assert np.allclose(deepfi_pipeline.load_from_csv(tmp_path / "named.csv"), X, atol=1e-6)


def test_converter_parses_coordinate_codes():
    assert convert_qiang_dataset.parse_coordinate_stem("coordinate1203") == (12, 3)
    assert convert_qiang_dataset.parse_coordinate_stem("coordinate 105") == (1, 5)
    with pytest.raises(ValueError):
        convert_qiang_dataset.parse_coordinate_stem("coordinate12")


def test_converter_rerun_does_not_duplicate_recordings(tmp_path, monkeypatch):
    src = tmp_path / "src" / "Lab"
    src.mkdir(parents=True)
    sio.savemat(src / "coordinate1203.mat", {"csi": np.ones((5, 90))})
    sio.savemat(src / "coordinate0101.mat", {"csi": np.zeros((5, 90))})
    dst = tmp_path / "dst"
    _run_converter(monkeypatch, "--src", str(src), "--dst", str(dst), "--copy")
    _run_converter(monkeypatch, "--src", str(src), "--dst", str(dst), "--copy")
    files = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*.mat"))
    assert files == ["x_12_y_3/coordinate1203.mat", "x_1_y_1/coordinate0101.mat"]


def test_converter_keeps_different_recordings_with_the_same_name(tmp_path, monkeypatch):
    for scenario, value in (("a", 1.0), ("b", 2.0)):
        d = tmp_path / "src" / scenario
        d.mkdir(parents=True)
        sio.savemat(d / "coordinate0101.mat", {"csi": np.full((5, 90), value)})
    dst = tmp_path / "dst"
    _run_converter(monkeypatch, "--src", str(tmp_path / "src"), "--dst", str(dst), "--copy")
    assert len(list((dst / "x_1_y_1").glob("*.mat"))) == 2


# ---------------------------------------------------------------- Lab / Meeting Room prepare

def _prepare(raw_root, out_dir, grid_spacing_m=None):
    args = argparse.Namespace(
        raw_root=str(raw_root), out_dir=str(out_dir), train_ratio=0.75,
        grid_spacing_m=grid_spacing_m, max_packets_per_rp=None,
    )
    deepfi_pipeline.cmd_prepare(args)
    return load_processed(out_dir / "processed_dataset.npz")


def test_prepare_reports_grid_units_by_default(raw_root, tmp_path):
    d = _prepare(raw_root, tmp_path / "p")
    assert d["coord_unit"] == "grid"
    coords = sorted(tuple(v.tolist()) for v in d["rp_coords"].values())
    assert coords == [(0.0, 0.0), (0.0, 2.0), (1.0, 0.0)]


def test_prepare_scales_coordinates_when_spacing_is_given(raw_root, tmp_path):
    d = _prepare(raw_root, tmp_path / "p", grid_spacing_m=0.5)
    assert d["coord_unit"] == "m"
    coords = sorted(tuple(v.tolist()) for v in d["rp_coords"].values())
    assert coords == [(0.0, 0.0), (0.0, 1.0), (0.5, 0.0)]
    assert {tuple(r) for r in d["y_test"].tolist()} <= set(coords)


def test_prepare_survives_neg_inf_in_raw_files(raw_root, tmp_path):
    f = sorted(raw_root.rglob("*.npy"))[0]
    a = np.load(f)
    a[3, :71] = -np.inf
    np.save(f, a)
    d = _prepare(raw_root, tmp_path / "p")
    assert np.isfinite(d["X_train"]).all() and np.isfinite(d["X_test"]).all()


def test_prepare_records_one_recording_id_per_file(raw_root, tmp_path):
    d = _prepare(raw_root, tmp_path / "p")
    # 3 RPs x 2 files of 40 packets; the 75 % split puts file 1's last 20 packets in test.
    assert len(np.unique(d["rec_train"])) == 6
    assert len(np.unique(d["rec_test"])) == 3
    for rp in np.unique(d["rp_train"]):
        assert len(np.unique(d["rec_train"][d["rp_train"] == rp])) == 2

import numpy as np
import pytest

pytest.importorskip("torch")


def test_nexmon_capture_reader(tmp_path):
    import struct
    import csi_extra_datasets as extra
    iq = np.zeros((64, 2), dtype="<i2")
    iq[:, 0] = np.arange(64)                                     # bin k has amplitude k
    body = b"\x11" * 4 + bytes(14) + iq.tobytes()
    packet = bytes(42) + body
    path = tmp_path / "x.pcap"
    path.write_bytes(bytes(24) + (struct.pack("<IIII", 1, 0, len(packet), len(packet)) + packet) * 3)
    X = extra.read_nexmon(path)
    assert X.shape == (3, 56)
    assert X[0].tolist() == list(range(36, 64)) + list(range(1, 29))     # negative frequencies first, no centre bin
    wide = bytes(42) + b"\x11" * 4 + bytes(14) + bytes(4 * 256)            # an 80 MHz frame has 256 subcarriers
    path.write_bytes(bytes(24) + struct.pack("<IIII", 1, 0, len(wide), len(wide)) + wide)
    with pytest.raises(ValueError, match="Only 20 MHz"):
        extra.read_nexmon(path)
    path.write_bytes(bytes(24))
    with pytest.raises(ValueError, match="no CSI frames"):
        extra.read_nexmon(path)


def test_spacing_split_tests_the_points_furthest_from_training():
    import csi_extra_datasets as extra
    xy = np.array([(x / 100, y) for y in (0.0, 0.5) for x in range(201)])
    for spacing in (0.02, 0.1, 0.5):
        tr, va, te, _ = extra.spacing_split(xy, spacing)
        gap = lambda a, b: np.abs(xy[a][:, None] - xy[b][None]).sum(axis=2).min(axis=1)
        assert np.allclose(gap(te, tr), spacing / 2) and np.allclose(gap(va, tr), spacing / 2)
        assert len(va) and len(te) and gap(te, va).min() >= spacing - 1e-9      # settings are not chosen next to a test point
    with pytest.raises(ValueError, match="at least 0.02"):
        extra.spacing_split(xy, 0.01)


def test_uji_reader(tmp_path):
    import uji_benchmark as uji
    head = "WAP001,WAP002,LONGITUDE,LATITUDE,FLOOR,BUILDINGID,SPACEID,RELATIVEPOSITION,USERID,PHONEID,TIMESTAMP"
    (tmp_path / "t.csv").write_text(head + "\n-60,100,-7690,4864750,2,1,0,0,3,4,1370000000\n100,100,-7690,4864750,2,1,0,0,3,4,1370000000\n")
    traces, groups = uji.read_uji(tmp_path / "t.csv")
    assert len(traces) == len(groups) == 1                       # a scan that heard nothing is dropped
    assert traces[0].floor == "building 1 floor 2" and traces[0].scans[0][1] == ["WAP001"]
    assert np.allclose(traces[0].waypoints[0, 1:], [10, 10])


def test_csu_tests_are_the_same_spot_or_the_moved_point():
    import csi_extra_datasets as extra
    recordings = {"a": np.arange(1000.0)[:, None] * np.ones(3), "b": 5000 + np.arange(2000.0)[:, None] * np.ones(3)}
    where = {"a": (0.0, 0.0), "b": (3.0, 0.0)}
    tests = {"b": (np.full((100, 3), -1.0), (3.5, 0.0))}
    train, held = extra.csu_splits(recordings, tests, where, "same-spot", max_packets=50)
    assert [len(X) for _, X, _ in train] == [50, 50] and [len(X) for _, X, _ in held] == [100, 200]
    assert train[0][1].max() < 800 and held[0][1].min() >= 900             # a tenth of the recording lies between them
    assert held[1][2] == (3.0, 0.0)
    train, held = extra.csu_splits(recordings, tests, where, "moved", max_packets=50)
    assert train[0][1].max() == 999 and len(held) == 1                      # only "b" has a test recording
    assert held[0][0] == 1 and held[0][2] == (3.5, 0.0) and (held[0][1] == -1).all()


def test_coherence_follows_a_repeating_field():
    import csi_extra_datasets as extra
    rng, x = np.random.default_rng(0), np.arange(300)
    F = np.stack([np.cos(2 * np.pi * x / 10 + p) for p in rng.uniform(0, 6.28, 40)], axis=1) + rng.normal(0, 0.05, (300, 40))
    found = {d: c for d, c, _ in extra.coherence(F, x, np.zeros(300, dtype=int), [1, 5, 10, 300])}
    assert found[10] > 0.95 and found[5] < -0.9 and 0.5 < found[1] < 0.95 and np.isnan(found[300])
    two_lines = extra.coherence(np.concatenate([F, F]), np.concatenate([x, x]), np.repeat([0, 50], 300), [10])
    assert two_lines[0][2] == 2 * 290                                       # pairs never cross from one line to another

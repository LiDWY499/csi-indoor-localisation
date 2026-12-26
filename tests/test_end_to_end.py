import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import SRC, write_raw_layout

pytest.importorskip("torch")


def run(script, *args):
    cmd = [sys.executable, str(SRC / script), *map(str, args)]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=SRC)
    assert res.returncode == 0, f"{' '.join(cmd)}\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}"
    return res.stdout


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    raw = write_raw_layout(root / "raw", coords=((0, 0), (3, 0), (0, 4)), packets_per_file=60)
    run("deepfi_pipeline.py", "prepare", "--raw-root", raw, "--out-dir", root / "proc", "--train-ratio", "0.75")
    return root / "proc" / "processed_dataset.npz"


def read_metrics(path: Path):
    m = json.loads(path.read_text(encoding="utf-8"))
    assert m["coord_unit"] == "grid"
    assert np.isfinite(m["mean_error_grid"])
    return m


SMALL = ["--epochs", "2", "--batch-size", "16", "--window-size", "5", "--cpu"]


@pytest.mark.parametrize("script,ckpt,extra", [
    ("cnn_csi_windowed.py", "best_cnn.pt", ["--channels", "8"]),
    ("tcn_csi_windowed.py", "best_tcn.pt", ["--channels", "8", "--proj-dim", "8", "--levels", "2"]),
    ("transformer_csi_windowed.py", "best_transformer.pt", ["--d-model", "16", "--num-layers", "1", "--dim-feedforward", "32"]),
    ("transformer_csi_tuned.py", "best_transformer.pt", ["--d-model", "16", "--num-layers", "1", "--dim-feedforward", "32"]),
])
@pytest.mark.parametrize("val_split", ["block", "random"])
def test_neural_models_train_and_evaluate(processed, tmp_path, script, ckpt, extra, val_split):
    run(script, "train", "--processed", processed, "--out-dir", tmp_path / "run", *SMALL, *extra, "--val-split", val_split)
    model = tmp_path / "run" / "models" / ckpt
    assert model.exists()
    run(script, "evaluate", "--processed", processed, "--model", model, "--out-dir", tmp_path / "eval", "--cpu", "--no-progress")
    m = read_metrics(tmp_path / "eval" / "metrics.json")
    assert m["window_size"] == 5
    # 3 RPs x 30 test packets (one recording each) in windows of 5.
    assert m["num_estimates"] == 18


def test_tuning_runs_and_tests_only_the_selected_configuration(processed, tmp_path):
    out = run(
        "transformer_csi_tuned.py", "tune", "--processed", processed, "--out-dir", tmp_path / "tune",
        "--preset", "quick", "--max-runs", "2", "--epochs", "1", "--window-size", "5", "--cpu", "--no-progress",
    )
    ranked = json.loads((tmp_path / "tune" / "tune_results_ranked.json").read_text(encoding="utf-8"))
    assert len(ranked) == 2
    assert not any(k.startswith("test") or "mean_error_" in k for k in ranked[0])
    assert (tmp_path / "tune" / "best_run_test" / "metrics.json").exists()
    assert "Final ranking by validation error" in out


def test_classical_baselines(processed, tmp_path):
    run("classical_csi_baselines_windowed.py", "--processed", processed, "--out-dir", tmp_path / "cls",
        "--window-size", "5", "--models", "knn", "rf", "--rf-trees", "10", "--jobs", "1")
    per_model = json.loads((tmp_path / "cls" / "metrics_per_model.json").read_text(encoding="utf-8"))
    assert set(per_model) == {"knn", "rf"}
    for m in per_model.values():
        assert m["coord_unit"] == "grid" and m["num_estimates"] == 18


def test_deepfi_train_evaluate_and_packet_baselines(processed, tmp_path):
    run("deepfi_pipeline.py", "train", "--processed", processed, "--out-dir", tmp_path / "dfi",
        "--hidden-dims", "16", "12", "8", "4", "--epochs", "1", "--cpu")
    run("deepfi_pipeline.py", "evaluate", "--processed", processed, "--model-dir", tmp_path / "dfi",
        "--out-dir", tmp_path / "dfi_eval", "--window-size", "5", "--cpu", "--no-progress")
    m = read_metrics(tmp_path / "dfi_eval" / "metrics.json")
    assert m["num_estimates"] == 18
    run("deepfi_pipeline.py", "baselines", "--processed", processed, "--out-dir", tmp_path / "base", "--no-progress")

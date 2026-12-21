import pytest

pytest.importorskip("torch")

from transformer_csi_tuned import TrainConfig, get_tune_configs, rank_tuning_results  # noqa: E402


def test_ranking_uses_validation_results_only():
    results = [
        {"run": 1, "val_mean_error": 0.30, "val_nll": 0.1, "test_mean_error": 0.01},
        {"run": 2, "val_mean_error": 0.10, "val_nll": 0.9, "test_mean_error": 0.50},
        {"run": 3, "val_mean_error": 0.10, "val_nll": 0.2, "test_mean_error": 0.90},
    ]
    assert [r["run"] for r in rank_tuning_results(results)] == [3, 2, 1]


@pytest.mark.parametrize("preset,n", [("quick", 4), ("balanced", 6), ("overnight", 9)])
def test_presets_keep_the_shared_training_settings(preset, n):
    base = TrainConfig(window_size=7, epochs=3, seed=5, val_split="random")
    configs = get_tune_configs(preset, base)
    assert len(configs) == n
    assert all(c.window_size == 7 and c.epochs == 3 and c.seed == 5 and c.val_split == "random" for c in configs)

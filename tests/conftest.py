import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))


# Write a tiny raw dataset in the folder-per-reference-point layout that deepfi_pipeline reads.
# Each RP gets two recordings (files) whose amplitudes differ by class, so models can learn it.
def write_raw_layout(root: Path, coords=((0, 0), (1, 0), (0, 2)), packets_per_file=40, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    for k, (x, y) in enumerate(coords):
        folder = root / f"x_{x}_y_{y}"
        folder.mkdir(parents=True)
        for f in range(2):
            amp = rng.normal(loc=5.0 + 4.0 * k, scale=0.5, size=(packets_per_file, 90)).astype(np.float32)
            np.save(folder / f"coordinate{x}{y:02d}_{f}.npy", amp)
    return root


@pytest.fixture
def raw_root(tmp_path):
    return write_raw_layout(tmp_path / "raw")

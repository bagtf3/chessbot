import numpy as np
import pytest

from xerces.training.retrain_worker import miss_weights
from xerces.training.train_pytorch import normalize_bounded_mean


def test_zero_weights_stay_zero_and_mean_is_one():
    rng = np.random.default_rng(0)
    stored = rng.choice([0.0, 0.5, 1.0], size=20_000, p=[0.01, 0.04, 0.95]).astype(np.float32)
    w = miss_weights(rng.integers(0, 6, len(stored)), stored)
    out = normalize_bounded_mean(w).astype(np.float32)
    assert (out[stored == 0] == 0).all()
    assert out[stored > 0].min() >= np.float32(0.05) and out.max() <= 3.0
    assert out.mean(dtype=np.float64) == pytest.approx(1.0, abs=1e-6)


def test_weights_all_zero():
    assert (normalize_bounded_mean(np.zeros(8)) == 0).all()

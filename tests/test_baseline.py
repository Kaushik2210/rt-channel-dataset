"""Smoke test of the baseline on made-up data (not ray traced)."""
import numpy as np
import pytest

pytest.importorskip("torch")

from baseline import remove_timing, run
from chandata.channel import cfr
from chandata.store import save


def test_baseline_learns_an_easy_signal(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    los = rng.integers(0, 2, n)
    # Line of sight: one path. Otherwise: four paths with spread-out delays.
    h = []
    for flag in los:
        k = 1 if flag else 4
        a = (rng.standard_normal((4, k)) + 1j * rng.standard_normal((4, k))) / np.sqrt(k)
        h.append(cfr(a, rng.uniform(0, 3e-6, k), n_sc=64, scs_hz=30e3))
    arrays = {
        "h": np.stack(h),
        "position": rng.uniform(0, 100, (n, 3)).astype(np.float32),
        "los": los.astype(np.uint8),
        "path_gain_db": np.zeros(n, np.float32),
        "delay_spread_ns": np.zeros(n, np.float32),
        "first_delay_ns": np.zeros(n, np.float32),
        "n_paths": np.where(los, 1, 4).astype(np.int16),
        "split": np.repeat([0, 1, 2], [200, 50, 50]).astype(np.uint8),
    }
    save(tmp_path, arrays, {})
    result = run(tmp_path, epochs=6)
    assert result["n_train"] == 200 and result["n_test"] == 50
    assert result["los_accuracy"] > result["los_guess_accuracy"] + 0.2


def test_remove_timing_moves_first_path_to_zero_delay():
    import torch

    tau = 700e-9
    h = cfr(np.array([[1.0 + 0j]]), np.array([tau]), n_sc=64, scs_hz=30e3)
    x = torch.from_numpy(np.stack([h.real, h.imag])[None])
    out = remove_timing(x, torch.tensor([tau * 1e9]), 30e3)
    np.testing.assert_allclose(out[0, 0].numpy(), 1.0, atol=1e-5)
    np.testing.assert_allclose(out[0, 1].numpy(), 0.0, atol=1e-5)

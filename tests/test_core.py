import numpy as np
import pytest

from chandata.channel import cfr, path_labels
from chandata.split import SPLITS, spatial_split
from chandata.store import load, save, verify


def test_single_path_at_zero_delay_is_flat():
    a = np.array([[0.5 + 0.0j]])  # (antennas, paths)
    h = cfr(a, np.array([0.0]), n_sc=64, scs_hz=30e3)
    assert h.shape == (1, 64)
    assert h.dtype == np.complex64
    np.testing.assert_allclose(h, 0.5, atol=1e-6)


def test_delay_gives_linear_phase():
    tau = 100e-9
    h = cfr(np.array([[1.0 + 0j]]), np.array([tau]), n_sc=64, scs_hz=30e3)
    step = np.angle(h[0, 1:] * np.conj(h[0, :-1]))
    np.testing.assert_allclose(step, -2 * np.pi * 30e3 * tau, atol=1e-5)


def test_centre_subcarrier_is_at_carrier_frequency():
    h = cfr(np.array([[1.0 + 0j]]), np.array([1e-6]), n_sc=64, scs_hz=30e3)
    assert h[0, 32] == pytest.approx(1.0 + 0j, abs=1e-6)


def test_labels_two_equal_paths():
    a = np.array([[1.0, 1.0j]])
    lab = path_labels(a, np.array([100e-9, 300e-9]))
    assert lab["path_gain_db"] == pytest.approx(10 * np.log10(2))
    assert lab["delay_spread_ns"] == pytest.approx(100.0)
    assert lab["first_delay_ns"] == pytest.approx(100.0)
    assert lab["n_paths"] == 2


def test_labels_need_at_least_one_path():
    with pytest.raises(ValueError):
        path_labels(np.zeros((1, 0), complex), np.zeros(0))


def grid_positions():
    g = np.arange(0.0, 200.0, 4.0)
    x, y = np.meshgrid(g, g)
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, 1.5)], axis=1)


def test_spatial_split_keeps_each_block_in_one_split():
    pos = grid_positions()
    s = spatial_split(pos, block_m=20.0, seed=0)
    blocks = [tuple(b) for b in np.floor(pos[:, :2] / 20.0).astype(int)]
    seen = {}
    for b, v in zip(blocks, s):
        assert seen.setdefault(b, v) == v


def test_spatial_split_fractions_and_determinism():
    pos = grid_positions()
    s = spatial_split(pos, block_m=20.0, seed=0)
    frac = [(s == i).mean() for i in range(len(SPLITS))]
    assert frac == pytest.approx([0.7, 0.15, 0.15], abs=0.03)
    np.testing.assert_array_equal(s, spatial_split(pos, block_m=20.0, seed=0))
    assert not np.array_equal(s, spatial_split(pos, block_m=20.0, seed=1))


def tiny_arrays(n=10):
    rng = np.random.default_rng(0)
    return {
        "h": (rng.standard_normal((n, 2, 8)) + 1j * rng.standard_normal((n, 2, 8))).astype(np.complex64),
        "position": rng.uniform(0, 100, (n, 3)).astype(np.float32),
        "los": (np.arange(n) % 2).astype(np.uint8),
        "path_gain_db": rng.uniform(-120, -60, n).astype(np.float32),
        "delay_spread_ns": rng.uniform(0, 300, n).astype(np.float32),
        "first_delay_ns": rng.uniform(0, 900, n).astype(np.float32),
        "n_paths": rng.integers(1, 9, n).astype(np.int16),
        "split": (np.arange(n) % 3).astype(np.uint8),
    }


def test_save_load_roundtrip_across_shards(tmp_path):
    arrays = tiny_arrays(10)
    save(tmp_path, arrays, {"scene": "test"}, shard_size=4)
    out, manifest = load(tmp_path)
    assert len(manifest["shards"]) == 3
    assert manifest["n_samples"] == 10
    assert manifest["meta"]["scene"] == "test"
    for k, v in arrays.items():
        np.testing.assert_array_equal(out[k], v)
    assert verify(tmp_path) == []


def test_save_rejects_mismatched_lengths(tmp_path):
    arrays = tiny_arrays(10)
    arrays["los"] = arrays["los"][:5]
    with pytest.raises(ValueError):
        save(tmp_path, arrays, {})


def test_save_rejects_non_finite_channel(tmp_path):
    arrays = tiny_arrays(4)
    arrays["h"][0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        save(tmp_path, arrays, {})


def test_verify_reports_a_corrupted_shard(tmp_path):
    save(tmp_path, tiny_arrays(8), {}, shard_size=4)
    victim = tmp_path / "shard_00001.npz"
    victim.write_bytes(victim.read_bytes()[:-10])
    problems = verify(tmp_path)
    assert len(problems) == 1 and "shard_00001" in problems[0]


def test_torch_dataset_filters_split_and_normalises(tmp_path):
    torch = pytest.importorskip("torch")
    from chandata.torch_data import ChannelDataset

    arrays = tiny_arrays(9)
    save(tmp_path, arrays, {})
    ds = ChannelDataset(tmp_path, split="val")
    assert len(ds) == 3
    x, y = ds[0]
    assert x.shape == (2, 2, 8) and x.dtype == torch.float32
    assert float((x**2).sum(dim=0).mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(y["path_gain_db"]) == pytest.approx(float(arrays["path_gain_db"][1]))
    np.testing.assert_allclose(y["position"].numpy(), arrays["position"][1])


def test_torch_dataset_rejects_unknown_split(tmp_path):
    pytest.importorskip("torch")
    from chandata.torch_data import ChannelDataset

    save(tmp_path, tiny_arrays(6), {})
    with pytest.raises(ValueError):
        ChannelDataset(tmp_path, split="validation")

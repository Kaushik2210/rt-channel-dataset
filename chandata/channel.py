"""Turn ray-traced paths into a frequency-domain channel and its labels.

`a` is the baseband path coefficient per antenna, shape (antennas, paths),
already including the carrier phase exp(-j 2 pi fc tau). `tau` is the delay of
each path in seconds, shape (paths,).
"""
import numpy as np


def subcarrier_freqs(n_sc, scs_hz):
    """Subcarrier offsets from the carrier; index n_sc // 2 is 0 Hz."""
    return (np.arange(n_sc) - n_sc // 2) * scs_hz


def cfr(a, tau, n_sc, scs_hz):
    """H[antenna, k] = sum over paths of a * exp(-j 2 pi f_k tau)."""
    phase = np.exp(-2j * np.pi * np.outer(tau, subcarrier_freqs(n_sc, scs_hz)))
    return (a @ phase).astype(np.complex64)


def path_labels(a, tau):
    """Large-scale labels computed from the paths themselves, not from H."""
    if tau.size == 0:
        raise ValueError("no paths: the receiver is not covered")
    power = np.mean(np.abs(a) ** 2, axis=0)
    total = power.sum()
    mean_delay = np.sum(power * tau) / total
    spread = np.sqrt(np.sum(power * (tau - mean_delay) ** 2) / total)
    return {
        "path_gain_db": float(10 * np.log10(total)),
        "delay_spread_ns": float(spread * 1e9),
        "first_delay_ns": float(tau.min() * 1e9),
        "n_paths": int(tau.size),
    }

"""Train/val/test split by map block.

Two receivers a couple of metres apart see almost the same channel. A random
split would put one in train and one in test and make every model look better
than it is, so whole square blocks of the map go into one split.
"""
import numpy as np

SPLITS = ("train", "val", "test")


def spatial_split(positions, block_m=20.0, fractions=(0.7, 0.15, 0.15), seed=0):
    """Return an array of split indices (into SPLITS), one per position."""
    cells = np.floor(positions[:, :2] / block_m).astype(np.int64)
    _, block_of, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    block_of = block_of.reshape(-1)
    order = np.random.default_rng(seed).permutation(counts.size)
    # Place each block by where its midpoint falls in the shuffled sample count.
    mid = (np.cumsum(counts[order]) - counts[order] / 2) / len(positions)
    split_of_block = np.empty(counts.size, dtype=np.uint8)
    split_of_block[order] = np.searchsorted(np.cumsum(fractions)[:-1], mid, side="right")
    return split_of_block[block_of]

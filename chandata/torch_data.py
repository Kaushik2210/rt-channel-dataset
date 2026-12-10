"""PyTorch loader."""
import numpy as np
import torch

from .split import SPLITS
from .store import load


class ChannelDataset(torch.utils.data.Dataset):
    """Each item is (x, labels).

    x is (2, antennas, subcarriers): real and imaginary parts of H, scaled to
    unit average power. The scale removed here is kept in
    labels["path_gain_db"], so a model cannot read it off the input by accident.
    """

    def __init__(self, root, split="train"):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        arrays, self.manifest = load(root)
        keep = arrays.pop("split") == SPLITS.index(split)
        h = arrays.pop("h")[keep]
        power = np.mean(np.abs(h) ** 2, axis=(1, 2), keepdims=True)
        h = h / np.sqrt(power)
        self.x = torch.from_numpy(np.stack([h.real, h.imag], axis=1).astype(np.float32))
        self.labels = {k: torch.from_numpy(v[keep]) for k, v in arrays.items()}

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], {k: v[i] for k, v in self.labels.items()}

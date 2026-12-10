"""Draw a dataset on the map:  python preview.py data/munich results/munich.png"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from chandata.split import SPLITS
from chandata.store import load


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("out")
    a = ap.parse_args()
    d, manifest = load(a.root)
    x, y = d["position"][:, 0], d["position"][:, 1]
    tx = manifest["meta"]["tx_position"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True, layout="constrained")
    dots = dict(s=2, linewidths=0)

    gain = axes[0].scatter(x, y, c=d["path_gain_db"], cmap="viridis", **dots)
    fig.colorbar(gain, ax=axes[0], label="path gain (dB)", shrink=0.8)
    axes[0].set_title("Signal strength")

    for ax, values, names, colors, title in (
        (axes[1], d["los"], ("blocked", "line of sight"), ["#7a7a7a", "#e69f00"], "Line of sight"),
        (axes[2], d["split"], SPLITS, ["#0072b2", "#e69f00", "#cc79a7"], "Split (by 20 m block)"),
    ):
        ax.scatter(x, y, c=values, cmap=ListedColormap(colors), vmin=0, vmax=len(colors) - 1, **dots)
        ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=n)
                           for n, c in zip(names, colors)], loc="upper right", fontsize=8)
        ax.set_title(title)

    for ax in axes:
        ax.plot(tx[0], tx[1], marker="*", ms=13, color="red", mec="white")
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(f"{len(x)} points -> {a.out}; median gain {np.median(d['path_gain_db']):.1f} dB")


if __name__ == "__main__":
    main()

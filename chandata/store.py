"""On-disk format: compressed .npz shards plus a manifest.json with checksums."""
import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
FIELDS = ("h", "position", "los", "path_gain_db", "delay_spread_ns",
          "first_delay_ns", "n_paths", "split")


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(root, arrays, meta, shard_size=2000):
    missing = [k for k in FIELDS if k not in arrays]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    lengths = {k: len(arrays[k]) for k in FIELDS}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"fields have different lengths: {lengths}")
    n = lengths["h"]
    for k in FIELDS:
        if not np.all(np.isfinite(arrays[k])):
            raise ValueError(f"{k} contains NaN or infinity")

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    shards = []
    for i, start in enumerate(range(0, n, shard_size)):
        name = f"shard_{i:05d}.npz"
        np.savez_compressed(root / name, **{k: arrays[k][start:start + shard_size] for k in FIELDS})
        shards.append({"file": name, "n": min(shard_size, n - start), "sha256": _sha256(root / name)})
    manifest = {"format_version": FORMAT_VERSION, "n_samples": n, "meta": meta, "shards": shards}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_manifest(root):
    manifest = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format_version"] != FORMAT_VERSION:
        raise ValueError(f"unsupported format version {manifest['format_version']}")
    return manifest


def load(root):
    """Return (arrays, manifest) with all shards concatenated in order."""
    manifest = read_manifest(root)
    parts = {k: [] for k in FIELDS}
    for shard in manifest["shards"]:
        with np.load(Path(root) / shard["file"]) as z:
            for k in FIELDS:
                parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}, manifest


def verify(root):
    """Return a list of problems; an empty list means the files are intact."""
    problems = []
    for shard in read_manifest(root)["shards"]:
        path = Path(root) / shard["file"]
        if not path.exists():
            problems.append(f"{shard['file']}: missing")
        elif _sha256(path) != shard["sha256"]:
            problems.append(f"{shard['file']}: checksum mismatch")
    return problems

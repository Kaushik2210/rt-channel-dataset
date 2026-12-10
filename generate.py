"""Generate a dataset:  python generate.py --scene munich --samples 5000 --out data/munich"""
import argparse
import time

from chandata.raytrace import Config, generate
from chandata.split import SPLITS
from chandata.store import save, verify


def main():
    d = Config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=5000)
    ap.add_argument("--scene", default=d.scene)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--rays", type=int, default=d.samples_per_src, help="rays per transmitter")
    ap.add_argument("--batch", type=int, default=d.batch, help="receivers traced at once")
    a = ap.parse_args()

    cfg = Config(scene=a.scene, seed=a.seed, samples_per_src=a.rays, batch=a.batch)
    start = time.time()
    arrays, meta = generate(cfg, a.samples)
    meta["generation_seconds"] = round(time.time() - start, 1)
    save(a.out, arrays, meta)

    problems = verify(a.out)
    if problems:
        raise SystemExit("\n".join(problems))
    counts = {name: int((arrays["split"] == i).sum()) for i, name in enumerate(SPLITS)}
    print(f"wrote {len(arrays['h'])} samples to {a.out} in {meta['generation_seconds']} s")
    print(f"splits: {counts}, line of sight: {arrays['los'].mean():.1%}")


if __name__ == "__main__":
    main()

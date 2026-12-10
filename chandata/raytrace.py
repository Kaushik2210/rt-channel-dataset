"""Sample outdoor receiver positions in a Sionna RT scene and trace the channel.

Needs sionna-rt. On a machine without an NVIDIA GPU it also needs the LLVM
shared library (set DRJIT_LIBLLVM_PATH if it is not found).
"""
from dataclasses import asdict, dataclass

import numpy as np

from .channel import cfr, path_labels
from .split import spatial_split


@dataclass
class Config:
    scene: str = "munich"
    carrier_hz: float = 3.5e9
    scs_hz: float = 30e3
    n_sc: int = 256
    n_tx_ant: int = 8
    tx_position: tuple = (8.5, 21.0, 27.0)
    tx_look_at: tuple = (45.0, 90.0, 1.5)
    rx_height: float = 1.5
    area: tuple = (-150.0, 150.0, -150.0, 150.0)  # x_min, x_max, y_min, y_max
    max_depth: int = 4
    samples_per_src: int = 1_000_000
    batch: int = 100
    seed: int = 0


def load_scene(cfg):
    import sionna.rt as rt

    scene = rt.load_scene(getattr(rt.scene, cfg.scene))
    scene.frequency = cfg.carrier_hz
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=cfg.n_tx_ant,
                                    pattern="tr38901", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1,
                                    pattern="iso", polarization="V")
    tx = rt.Transmitter(name="tx", position=list(cfg.tx_position))
    scene.add(tx)
    tx.look_at(list(cfg.tx_look_at))
    return scene


def is_outdoor(scene, xy, rx_height):
    """A point is outdoors if a ray cast straight down first hits below it.

    Inside a building the ray hits the roof, which is above the receiver.
    """
    import drjit as dr
    import mitsuba as mi

    n = len(xy)
    origin = mi.Point3f(mi.Float(xy[:, 0].astype(np.float32)),
                        mi.Float(xy[:, 1].astype(np.float32)),
                        dr.full(mi.Float, 1000.0, n))
    hit = scene.mi_scene.ray_intersect(mi.Ray3f(o=origin, d=mi.Vector3f(0, 0, -1)))
    valid = np.array(hit.is_valid())
    ground_z = np.array(hit.p.z)
    return valid & (ground_z < rx_height - 0.5)


def sample_positions(scene, cfg, n, rng):
    x_min, x_max, y_min, y_max = cfg.area
    xy = rng.uniform((x_min, y_min), (x_max, y_max), size=(n, 2))
    xy = xy[is_outdoor(scene, xy, cfg.rx_height)]
    return np.column_stack([xy, np.full(len(xy), cfg.rx_height)])


def trace(scene, cfg, positions):
    """Trace one batch. Returns a list with one entry per position:
    None if nothing reaches it, else (a, tau, los) with a of shape (ant, paths).
    """
    import sionna.rt as rt

    names = [f"rx{i}" for i in range(len(positions))]
    for name, p in zip(names, positions):
        scene.add(rt.Receiver(name=name, position=[float(v) for v in p]))
    try:
        paths = rt.PathSolver()(scene, max_depth=cfg.max_depth,
                                samples_per_src=cfg.samples_per_src,
                                synthetic_array=True, seed=cfg.seed + 1)
        a, tau = paths.cir(normalize_delays=False, out_type="numpy")
        a = a[:, 0, 0, :, :, 0]            # (rx, tx_ant, paths)
        tau = np.asarray(tau)[:, 0, :]     # (rx, paths)
        valid = paths.valid.numpy()[:, 0, :]
        first_hit = paths.interactions.numpy()[0][:, 0, :]
    finally:
        for name in names:
            scene.remove(name)

    out = []
    for i in range(len(positions)):
        keep = valid[i] & (np.sum(np.abs(a[i]) ** 2, axis=0) > 0)
        if not keep.any():
            out.append(None)
            continue
        los = bool(np.any(first_hit[i][keep] == 0))  # a path with no bounce
        out.append((a[i][:, keep], tau[i][keep], los))
    return out


def generate(cfg, n_samples, log=print):
    """Return (arrays, meta) ready for store.save."""
    scene = load_scene(cfg)
    rng = np.random.default_rng(cfg.seed)
    rows, uncovered = [], 0
    while len(rows) < n_samples:
        positions = sample_positions(scene, cfg, 2 * cfg.batch, rng)[:cfg.batch]
        if len(positions) == 0:
            raise RuntimeError("no outdoor points found in the area")
        for p, res in zip(positions, trace(scene, cfg, positions)):
            if res is None:
                uncovered += 1
            elif len(rows) < n_samples:
                a, tau, los = res
                rows.append({"h": cfr(a, tau, cfg.n_sc, cfg.scs_hz), "position": p,
                             "los": los, **path_labels(a, tau)})
        if not rows:
            raise RuntimeError("no receiver got any path; check the transmitter position")
        log(f"{len(rows)}/{n_samples} samples ({uncovered} uncovered points skipped)")

    def column(key, dtype):
        return np.array([r[key] for r in rows], dtype=dtype)

    arrays = {
        "h": np.stack([r["h"] for r in rows]),
        "position": column("position", np.float32),
        "los": column("los", np.uint8),
        "path_gain_db": column("path_gain_db", np.float32),
        "delay_spread_ns": column("delay_spread_ns", np.float32),
        "first_delay_ns": column("first_delay_ns", np.float32),
        "n_paths": column("n_paths", np.int16),
    }
    arrays["split"] = spatial_split(arrays["position"], seed=cfg.seed)
    meta = {**asdict(cfg), "uncovered_points_skipped": uncovered}
    return arrays, meta

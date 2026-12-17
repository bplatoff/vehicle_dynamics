"""Dataset container, storage and rollout windows.

States x = (v_x, v_y, r), inputs u = (delta, a), sampled at DT. A window starting at
sample k uses x[k] as the initial state, u[k:k+H] as zero-order-hold inputs, and
x[k+1:k+H+1] as targets.
"""
import json
from dataclasses import dataclass

import numpy as np

from .vehicle import DT

STATE_NAMES = ("v_x", "v_y", "r")
INPUT_NAMES = ("delta", "a")


@dataclass
class Run:
    t: np.ndarray  # (n,)
    x: np.ndarray  # (n, 3)
    u: np.ndarray  # (n, 2)
    meta: dict

    def lateral_accel(self):
        """a_y = dv_y/dt + r v_x (body frame)."""
        return np.gradient(self.x[:, 1], DT) + self.x[:, 2] * self.x[:, 0]


def save_runs(path, runs):
    lengths = np.array([len(r.t) for r in runs])
    np.savez_compressed(
        path,
        t=np.concatenate([r.t for r in runs]),
        x=np.concatenate([r.x for r in runs]),
        u=np.concatenate([r.u for r in runs]),
        lengths=lengths,
        meta=json.dumps([r.meta for r in runs]),
    )


def load_runs(path, split=None):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    bounds = np.concatenate([[0], np.cumsum(d["lengths"])])
    runs = [Run(d["t"][a:b], d["x"][a:b], d["u"][a:b], m)
            for a, b, m in zip(bounds[:-1], bounds[1:], meta)]
    if split is not None:
        splits = {split} if isinstance(split, str) else set(split)
        runs = [r for r in runs if r.meta["split"] in splits]
    return runs


def windows(runs, horizon, stride):
    """Stack all length-`horizon` windows (start every `stride` samples).

    Returns x0 (N, 3), us (N, H, 2), xs (N, H, 3).
    """
    x0, us, xs = [], [], []
    for r in runs:
        for k in range(0, len(r.t) - horizon, stride):
            x0.append(r.x[k])
            us.append(r.u[k:k + horizon])
            xs.append(r.x[k + 1:k + horizon + 1])
    if not x0:
        return np.zeros((0, 3)), np.zeros((0, horizon, 2)), np.zeros((0, horizon, 3))
    return np.stack(x0), np.stack(us), np.stack(xs)

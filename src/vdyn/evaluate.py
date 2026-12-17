"""Rollout error metrics.

Error at horizon H = RMSE over every predicted sample of every window of length H
(trajectory RMSE, the same quantity the rollout loss penalizes), reported per state.
Windows start every `stride` samples from the true state.
"""
import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .data import STATE_NAMES, windows
from .integrate import batch_rollout
from .vehicle import DT

HORIZONS_S = (0.1, 0.5, 1.0, 2.0, 3.0)


@eqx.filter_jit
def _predict(model, x0s, uss):
    return batch_rollout(model, x0s, uss)


def rollout_rmse(model, runs, horizon_s, stride=25, chunk=2048):
    H = int(round(horizon_s / DT))
    x0, us, xs = windows(runs, H, stride)
    if len(x0) == 0:
        return dict(n_windows=0, **{k: float("nan") for k in STATE_NAMES})
    sq = np.zeros(3)
    for i in range(0, len(x0), chunk):
        pred = np.asarray(_predict(model, jnp.asarray(x0[i:i + chunk], jnp.float32),
                                   jnp.asarray(us[i:i + chunk], jnp.float32)))
        sq += ((pred - xs[i:i + chunk]) ** 2).sum(axis=(0, 1))
    rmse = np.sqrt(sq / (len(x0) * H))
    return dict(n_windows=len(x0), **dict(zip(STATE_NAMES, map(float, rmse))))


def error_vs_horizon(model, runs, horizons_s=HORIZONS_S, stride=25):
    return {h: rollout_rmse(model, runs, h, stride) for h in horizons_s}


def format_table(results, title=""):
    lines = [title, f"{'horizon':>8} {'windows':>8} " + " ".join(f"{n:>10}" for n in STATE_NAMES)]
    for h, r in results.items():
        lines.append(f"{h:>7.1f}s {r['n_windows']:>8d} " +
                     " ".join(f"{r[n]:>10.4f}" for n in STATE_NAMES))
    return "\n".join(lines)

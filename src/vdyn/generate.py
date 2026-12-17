"""Ground-truth data from the CommonRoad multi-body model, integrated with scipy solve_ivp.

The multi-body model takes steering *rate* as input, so a proportional controller tracks
the maneuver's desired steering angle. Each run is stopped early if the vehicle loses
control (|sideslip| > BETA_MAX), slows below VX_MIN, or the state stops being finite:
the multi-body model is unreliable once it spins, and the bicycle model's slip angles
need v_x well above zero. Runs also stop at wheel lock or spin-up (|longitudinal slip| >
SLIP_MAX): the model has no ABS, and a locked wheel makes the ODE very stiff.
"""
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from vehiclemodels.init_mb import init_mb
from vehiclemodels.utils.acceleration_constraints import acceleration_constraints
from vehiclemodels.vehicle_dynamics_mb import vehicle_dynamics_mb

from .data import Run, save_runs
from .maneuvers import MANEUVERS
from .vehicle import (DT, MB_DELTA, MB_VX, MB_VY, MB_WHEEL_SPEEDS, MB_YAW_RATE,
                      bicycle_geometry, mb_params)

K_STEER = 20.0  # steering tracking gain [1/s]
BETA_MAX = 0.2  # loss-of-control threshold on sideslip [rad]
VX_MIN = 3.0  # [m/s]
SLIP_MAX = 0.3  # wheel lock / spin-up threshold on longitudinal slip (the model has no ABS/TCS)
MAX_EVALS = 400_000  # right-hand-side budget per run; a run that exceeds it is dropped
MIN_DURATION = 2.0  # discard runs truncated below this [s]

TRAIN_MANEUVERS = ("step_steer", "ramp_steer", "chirp", "random_smooth", "combined")
TEST_A_MANEUVERS = ("sine_with_dwell", "double_lane_change")
TRAIN_SPEEDS = (5.0, 20.0)
TEST_B_SPEEDS = (20.0, 30.0)
# Minimum initial speed per maneuver: sine with dwell only reaches the grip limit within
# the steering-rate limit above ~16 m/s (see maneuvers.sine_with_dwell).
SPEED_FLOOR = {"sine_with_dwell": 16.0}


class _BudgetExceeded(Exception):
    pass


@dataclass
class RunSpec:
    run_id: int
    maneuver: str
    v0: float
    split: str
    seed: int


def simulate(spec: RunSpec, p=None) -> Run | None:
    """Integrate one maneuver. Returns None if it lost control within MIN_DURATION."""
    p = mb_params() if p is None else p
    L = bicycle_geometry(p).wheelbase
    rng = np.random.default_rng(spec.seed)
    man = MANEUVERS[spec.maneuver](rng, spec.v0, L)

    n_evals = 0

    def rhs(t, x):
        nonlocal n_evals
        n_evals += 1
        if n_evals > MAX_EVALS:
            raise _BudgetExceeded
        u = [K_STEER * (man.delta_des(t) - x[MB_DELTA]), man.accel_des(t)]
        return vehicle_dynamics_mb(list(x), u, p)  # list(): the model mutates its input

    def lost_control(t, x):
        vx = x[MB_VX]
        if not np.all(np.isfinite(x)):
            return -1.0
        slip = 1.0 - p.R_w * np.asarray(x[MB_WHEEL_SPEEDS]) / vx
        return min(BETA_MAX - abs(np.arctan2(x[MB_VY], vx)), vx - VX_MIN,
                   SLIP_MAX - np.abs(slip).max())

    lost_control.terminal = True

    x0 = init_mb([0, 0, 0, spec.v0, 0, 0, 0], p)
    t_eval = np.arange(0, man.duration, DT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            sol = solve_ivp(rhs, (0, t_eval[-1]), x0, method="LSODA", t_eval=t_eval,
                            max_step=DT, rtol=1e-6, atol=1e-8, events=lost_control)
        except _BudgetExceeded:
            return None

    y = sol.y
    n = y.shape[1]
    if sol.status == 1:  # event fired: drop the last 0.1 s before loss of control
        n = max(n - 10, 0)
    finite = np.isfinite(y[:, :n]).all(axis=0)
    if not finite.all():
        n = int(np.argmin(finite))
    if n * DT < MIN_DURATION:
        return None

    vx, vy, r, delta = y[MB_VX, :n], y[MB_VY, :n], y[MB_YAW_RATE, :n], y[MB_DELTA, :n]
    t = sol.t[:n]
    # Acceleration actually applied by the model (after its speed-dependent limit).
    a = np.array([acceleration_constraints(v, man.accel_des(tk), p.longitudinal)
                  for v, tk in zip(vx, t)])
    meta = dict(run_id=spec.run_id, maneuver=spec.maneuver, v0=spec.v0, split=spec.split,
                seed=spec.seed, truncated=bool(n < len(t_eval)),
                **{k: float(v) for k, v in man.meta.items()})
    return Run(t=t, x=np.stack([vx, vy, r], 1), u=np.stack([delta, a], 1), meta=meta)


def make_specs(n_train_pool=200, n_test_a=50, n_test_b=70, val_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    specs = []

    def add(maneuver, speeds, split):
        lo, hi = speeds
        lo = max(lo, SPEED_FLOOR.get(maneuver, lo))
        specs.append(RunSpec(len(specs), maneuver, float(rng.uniform(lo, hi)), split,
                             int(rng.integers(2**31))))

    for i in range(n_train_pool):
        split = "val" if rng.random() < val_frac else "train"
        add(TRAIN_MANEUVERS[i % len(TRAIN_MANEUVERS)], TRAIN_SPEEDS, split)
    for i in range(n_test_a):
        add(TEST_A_MANEUVERS[i % len(TEST_A_MANEUVERS)], TRAIN_SPEEDS, "test_a")
    all_man = TRAIN_MANEUVERS + TEST_A_MANEUVERS
    for i in range(n_test_b):
        add(all_man[i % len(all_man)], TEST_B_SPEEDS, "test_b")
    return specs


def generate(path, workers=None, **kw):
    specs = make_specs(**kw)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(simulate, specs, chunksize=4))
    kept = [r for r in runs if r is not None]
    dropped = [s for s, r in zip(specs, runs) if r is None]
    save_runs(path, kept)
    return kept, dropped


def summarize(runs):
    rows = {}
    for r in runs:
        s = rows.setdefault(r.meta["split"], dict(runs=0, seconds=0.0, truncated=0, max_ay=0.0))
        s["runs"] += 1
        s["seconds"] += len(r.t) * DT
        s["truncated"] += r.meta["truncated"]
        s["max_ay"] = max(s["max_ay"], float(np.abs(r.lateral_accel()).max()))
    return json.dumps(rows, indent=1)

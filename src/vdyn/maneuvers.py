"""Driver input profiles: desired steering angle and acceleration as functions of time.

Each maneuver builder takes a random generator and the initial speed and returns a
`Maneuver`. Steering amplitudes are set from a target lateral acceleration using the
neutral-steer relation delta = a_y * L / v^2, so a given target excites a similar
fraction of the grip limit at every speed. The multi-body model rate-limits steering
to 0.4 rad/s, so fast profiles are shaped by that limit; the recorded steering angle,
not the desired one, is what the models see.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

DELTA_MAX = 0.5  # cap on desired steering angle [rad]
STEER_RATE_MAX = 0.4  # multi-body model steering-rate limit [rad/s]


@dataclass
class Maneuver:
    name: str
    duration: float
    delta_des: Callable[[float], float]
    accel_des: Callable[[float], float]
    meta: dict = field(default_factory=dict)


def delta_for_ay(ay: float, v: float, wheelbase: float) -> float:
    return float(np.clip(ay * wheelbase / v**2, -DELTA_MAX, DELTA_MAX))


def _smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def _zero(t):
    return 0.0


def _target_ay(rng, lo=2.0, hi=9.0):
    return rng.uniform(lo, hi) * rng.choice([-1.0, 1.0])


def step_steer(rng, v0, L):
    ay = _target_ay(rng)
    A = delta_for_ay(ay, v0, L)
    t0 = rng.uniform(0.5, 1.5)
    rise = max(abs(A) / STEER_RATE_MAX, 0.15)
    T = rng.uniform(6, 10)
    return Maneuver("step_steer", T, lambda t: A * _smoothstep((t - t0) / rise), _zero,
                    dict(ay_target=ay, amplitude=A, t0=t0))


def ramp_steer(rng, v0, L):
    ay = _target_ay(rng, 7.0, 11.0)  # aim past the limit; spin cut-off truncates
    T = rng.uniform(8, 10)
    A = delta_for_ay(ay, v0, L)
    t0 = 0.5
    return Maneuver("ramp_steer", T, lambda t: A * np.clip((t - t0) / (T - t0), 0, 1), _zero,
                    dict(ay_target=ay, amplitude=A))


def sine_with_dwell(rng, v0, L, freq=0.7, dwell=0.5):
    """FMVSS 126: sine at 0.7 Hz, hold at the second peak for 0.5 s, return to zero.

    Aimed at the grip limit. The amplitude is capped so the sine stays within the
    steering-rate limit; otherwise the profile turns into a triangle with no dwell. The
    cap (~0.082 rad) only reaches the limit above ~16 m/s, so this maneuver is run at
    higher speeds (see SPEED_FLOOR in generate.py).
    """
    ay = _target_ay(rng, 7.0, 11.0)
    w = 2 * np.pi * freq
    A_cap = 0.9 * STEER_RATE_MAX / w
    A = float(np.clip(delta_for_ay(ay, v0, L), -A_cap, A_cap))
    t0 = rng.uniform(0.5, 1.5)
    t_peak2 = 0.75 / freq  # second (negative) peak of the sine

    def delta(t):
        s = t - t0
        if s <= 0:
            return 0.0
        if s <= t_peak2:
            return A * np.sin(w * s)
        if s <= t_peak2 + dwell:
            return -A
        s2 = s - dwell
        return A * np.sin(w * s2) if s2 <= 1.0 / freq else 0.0

    T = rng.uniform(6, 9)
    return Maneuver("sine_with_dwell", T, delta, _zero, dict(ay_target=ay, amplitude=A))


def chirp(rng, v0, L, f0=0.2, f1=3.0):
    ay = abs(_target_ay(rng, 2.0, 7.0))
    A = delta_for_ay(ay, v0, L)
    T = rng.uniform(8, 10)
    k = (f1 - f0) / T

    def delta(t):
        f = f0 + k * t
        amp = min(A, 0.9 * STEER_RATE_MAX / (2 * np.pi * f))  # respect the rate limit
        return amp * np.sin(2 * np.pi * (f0 * t + 0.5 * k * t**2))

    return Maneuver("chirp", T, delta, _zero, dict(ay_target=ay, amplitude=A))


def double_lane_change(rng, v0, L):
    """ISO 3888-style: one full steering sine to change lane, pause, mirror to return."""
    ay = _target_ay(rng, 3.0, 9.0)
    A = delta_for_ay(ay, v0, L)
    P = rng.uniform(1.5, 3.0)
    t1 = rng.uniform(0.5, 1.5)
    gap = rng.uniform(0.5, 1.5)
    t2 = t1 + P + gap

    def delta(t):
        if t1 <= t < t1 + P:
            return A * np.sin(2 * np.pi * (t - t1) / P)
        if t2 <= t < t2 + P:
            return -A * np.sin(2 * np.pi * (t - t2) / P)
        return 0.0

    T = max(rng.uniform(6, 10), t2 + P + 1.0)
    return Maneuver("double_lane_change", T, delta, _zero, dict(ay_target=ay, amplitude=A, period=P))


def _smooth_noise(rng, T, cutoff_hz, dt=0.01):
    """Gaussian-filtered white noise with unit std, returned as an interpolant."""
    n = int(T / dt) + 200
    sigma = 1.0 / (2 * np.pi * cutoff_hz * dt)
    k = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
    kernel = np.exp(-0.5 * (k / sigma) ** 2)
    sig = np.convolve(rng.standard_normal(n), kernel / kernel.sum(), mode="same")[100:-100]
    sig /= sig.std() + 1e-12
    ts = np.arange(len(sig)) * dt
    return lambda t: float(np.interp(t, ts, sig))


def random_smooth(rng, v0, L):
    ay = abs(_target_ay(rng, 2.0, 7.0))
    A = delta_for_ay(ay, v0, L) / 2.0  # ~2-sigma excursions reach the target
    a_std = rng.uniform(0.3, 1.5)
    T = rng.uniform(6, 10)
    nd = _smooth_noise(rng, T, rng.uniform(0.3, 1.0))
    na = _smooth_noise(rng, T, rng.uniform(0.1, 0.4))
    ramp = lambda t: _smoothstep(t / 0.5)  # start from a straight-line equilibrium
    return Maneuver("random_smooth", T,
                    lambda t: float(np.clip(ramp(t) * A * nd(t), -DELTA_MAX, DELTA_MAX)),
                    lambda t: ramp(t) * a_std * na(t),
                    dict(ay_target=ay, amplitude=A, a_std=a_std))


def combined(rng, v0, L):
    """Steady cornering, then brake or accelerate in the turn (combined slip)."""
    ay = _target_ay(rng, 2.0, 7.0)
    A = delta_for_ay(ay, v0, L)
    t0 = rng.uniform(0.5, 1.0)
    rise = max(abs(A) / STEER_RATE_MAX, 0.15)
    tb = t0 + rise + rng.uniform(1.0, 2.0)
    dur = rng.uniform(1.0, 2.5)
    ax = rng.uniform(-4.0, -1.0) if rng.random() < 0.7 else rng.uniform(1.0, 3.0)

    def accel(t):
        return ax * (_smoothstep((t - tb) / 0.2) - _smoothstep((t - tb - dur) / 0.2))

    T = rng.uniform(6, 10)
    return Maneuver("combined", T, lambda t: A * _smoothstep((t - t0) / rise), accel,
                    dict(ay_target=ay, amplitude=A, ax=ax))


MANEUVERS = {
    "step_steer": step_steer,
    "ramp_steer": ramp_steer,
    "sine_with_dwell": sine_with_dwell,
    "chirp": chirp,
    "double_lane_change": double_lane_change,
    "random_smooth": random_smooth,
    "combined": combined,
}

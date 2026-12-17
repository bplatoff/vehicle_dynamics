r"""Dynamic single-track (bicycle) model with linear tires.

State x = (v_x, v_y, r), input u = (delta, a). Slip angles and lateral tire forces:

    alpha_f = delta - atan((v_y + l_f r) / v_x)      F_yf = C_f alpha_f
    alpha_r =       - atan((v_y - l_r r) / v_x)      F_yr = C_r alpha_r

Equations of motion (body frame):

    dv_x/dt = a - F_yf sin(delta) / m + r v_y
    dv_y/dt = (F_yf cos(delta) + F_yr) / m - r v_x
    dr/dt   = (l_f F_yf cos(delta) - l_r F_yr) / I_z

Deliberately missing relative to the multi-body reference: tire saturation, combined
slip, load transfer, roll and suspension dynamics, steering compliance and wheel-spin
dynamics. (The CommonRoad multi-body model itself has no aero drag or rolling
resistance.) These gaps are what the learned residual is meant to capture.
"""
import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .vehicle import DT, BicycleGeometry, bicycle_geometry

VX_FLOOR = 1.0  # guard for the slip-angle division [m/s]


def slip_angles(x, u, l_f, l_r):
    vx = jnp.maximum(x[0], VX_FLOOR)
    alpha_f = u[0] - jnp.arctan((x[1] + l_f * x[2]) / vx)
    alpha_r = -jnp.arctan((x[1] - l_r * x[2]) / vx)
    return alpha_f, alpha_r


def bicycle_rhs(x, u, F_yf, F_yr, m, I_z, l_f, l_r):
    """Equations of motion given lateral axle forces."""
    vx, vy, r = x[0], x[1], x[2]
    delta, a = u[0], u[1]
    c, s = jnp.cos(delta), jnp.sin(delta)
    return jnp.stack([
        a - F_yf * s / m + r * vy,
        (F_yf * c + F_yr) / m - r * vx,
        (l_f * F_yf * c - l_r * F_yr) / I_z,
    ])


class LinearBicycle(eqx.Module):
    """White/light-grey box: geometry fixed, cornering stiffnesses are trainable arrays."""
    C_f: jnp.ndarray
    C_r: jnp.ndarray
    m: float = eqx.field(static=True)
    I_z: float = eqx.field(static=True)
    l_f: float = eqx.field(static=True)
    l_r: float = eqx.field(static=True)

    def __init__(self, C_f, C_r, geom: BicycleGeometry | None = None):
        geom = bicycle_geometry() if geom is None else geom
        self.C_f = jnp.asarray(C_f, dtype=jnp.float32)
        self.C_r = jnp.asarray(C_r, dtype=jnp.float32)
        self.m, self.I_z, self.l_f, self.l_r = geom.m, geom.I_z, geom.l_f, geom.l_r

    def tire_forces(self, x, u):
        alpha_f, alpha_r = slip_angles(x, u, self.l_f, self.l_r)
        return self.C_f * alpha_f, self.C_r * alpha_r

    def __call__(self, x, u):
        F_yf, F_yr = self.tire_forces(x, u)
        return bicycle_rhs(x, u, F_yf, F_yr, self.m, self.I_z, self.l_f, self.l_r)


def fit_cornering_stiffness(runs, geom: BicycleGeometry | None = None, ay_max=3.0, vx_min=5.0):
    """Least-squares C_f, C_r from the lateral and yaw equations on low-a_y samples.

    Uses finite-difference derivatives of v_y and r. Both equations are linear in
    (C_f, C_r); rows are scaled to accelerations so they are weighted comparably.
    """
    geom = bicycle_geometry() if geom is None else geom
    A_rows, b_rows = [], []
    for run in runs:
        vx, vy, r = run.x.T
        delta = run.u[:, 0]
        dvy, dr = np.gradient(vy, DT), np.gradient(r, DT)
        ay = dvy + r * vx
        keep = (np.abs(ay) < ay_max) & (vx > vx_min)
        if not keep.any():
            continue
        af = delta - np.arctan((vy + geom.l_f * r) / vx)
        ar = -np.arctan((vy - geom.l_r * r) / vx)
        c = np.cos(delta)
        # (dvy + r vx) = (C_f af c + C_r ar) / m
        A_rows.append(np.stack([af * c / geom.m, ar / geom.m], 1)[keep])
        b_rows.append(ay[keep])
        # dr = (l_f C_f af c - l_r C_r ar) / I_z, scaled by l_f to acceleration units
        s = geom.l_f
        A_rows.append(s * np.stack([geom.l_f * af * c / geom.I_z, -geom.l_r * ar / geom.I_z], 1)[keep])
        b_rows.append(s * dr[keep])
    A, b = np.concatenate(A_rows), np.concatenate(b_rows)
    (C_f, C_r), *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(C_f), float(C_r)

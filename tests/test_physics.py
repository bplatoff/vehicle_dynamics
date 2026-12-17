import jax.numpy as jnp
import numpy as np

from vdyn.data import Run
from vdyn.integrate import rollout
from vdyn.physics import LinearBicycle, fit_cornering_stiffness
from vdyn.vehicle import DT, bicycle_geometry

C_F, C_R = 60_000.0, 80_000.0


def test_straight_line_only_longitudinal_accel():
    dx = LinearBicycle(C_F, C_R)(jnp.array([15.0, 0.0, 0.0]), jnp.array([0.0, 1.5]))
    np.testing.assert_allclose(dx, [1.5, 0.0, 0.0], atol=1e-6)


def test_steady_state_yaw_rate_matches_understeer_gradient():
    g = bicycle_geometry()
    model = LinearBicycle(C_F, C_R, g)
    vx, delta = 15.0, 0.01
    # constant speed: cancel the longitudinal tire drag term so v_x stays put
    xs = rollout(lambda x, u: model(x, u) * jnp.array([0.0, 1.0, 1.0]),
                 jnp.array([vx, 0.0, 0.0]), jnp.tile(jnp.array([delta, 0.0]), (500, 1)))
    L = g.wheelbase
    K = g.m * (g.l_r * C_R - g.l_f * C_F) / (L * C_F * C_R)
    np.testing.assert_allclose(xs[-1, 2], vx * delta / (L + K * vx**2), rtol=2e-3)


def test_fit_recovers_known_stiffness():
    model = LinearBicycle(C_F, C_R)
    rng = np.random.default_rng(0)
    t = np.arange(0, 8, DT)
    runs = []
    for v0 in (8.0, 14.0, 19.0):
        delta = 0.3 / v0 * np.sin(2 * np.pi * 0.4 * t) + 0.01 * np.sin(2 * np.pi * 1.3 * t + rng.random())
        u = np.stack([delta, np.zeros_like(t)], 1)
        xs = np.asarray(rollout(model, jnp.array([v0, 0.0, 0.0]), jnp.asarray(u[:-1], jnp.float32)))
        runs.append(Run(t, np.vstack([[v0, 0, 0], xs]), u, {}))
    C_f, C_r = fit_cornering_stiffness(runs)
    np.testing.assert_allclose([C_f, C_r], [C_F, C_R], rtol=0.03)

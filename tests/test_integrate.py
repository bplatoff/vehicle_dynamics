import jax.numpy as jnp
import numpy as np

from vdyn.integrate import batch_rollout, rk4_step, rollout


def decay(x, u):
    return -x + u


def test_rk4_matches_analytic_decay():
    xs = rollout(decay, jnp.array([1.0]), jnp.zeros((100, 1)), dt=0.01)
    np.testing.assert_allclose(xs[-1, 0], np.exp(-1.0), rtol=1e-5)


def test_rollout_equals_python_loop_with_zoh_inputs():
    us = jnp.linspace(-1, 1, 20)[:, None]
    x, expected = jnp.array([0.3]), []
    for u in us:
        x = rk4_step(decay, x, u, 0.05)
        expected.append(x)
    np.testing.assert_allclose(rollout(decay, jnp.array([0.3]), us, 0.05), jnp.stack(expected), rtol=1e-5, atol=1e-7)


def test_batch_rollout_shape():
    out = batch_rollout(decay, jnp.ones((4, 3)), jnp.zeros((4, 7, 3)))
    assert out.shape == (4, 7, 3)

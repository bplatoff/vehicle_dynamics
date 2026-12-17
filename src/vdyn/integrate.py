"""Differentiable fixed-step integration: RK4 with zero-order-hold inputs, rolled out with lax.scan.

`f` is any callable f(x, u) -> dx/dt, including an Equinox module; gradients flow through
every step, so models can be trained on whole predicted trajectories.
"""
import jax

from .vehicle import DT


def rk4_step(f, x, u, dt=DT):
    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rollout(f, x0, us, dt=DT):
    """Predict x[1..H] from x0 and inputs us of shape (H, nu). Returns (H, nx)."""
    def step(x, u):
        x_next = rk4_step(f, x, u, dt)
        return x_next, x_next

    _, xs = jax.lax.scan(step, x0, us)
    return xs


def batch_rollout(f, x0s, uss, dt=DT):
    """vmap of `rollout` over a batch of windows: x0s (N, nx), uss (N, H, nu)."""
    return jax.vmap(lambda x0, us: rollout(f, x0, us, dt))(x0s, uss)

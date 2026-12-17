import numpy as np
import pytest

from vdyn.maneuvers import MANEUVERS, sine_with_dwell


@pytest.mark.parametrize("name", list(MANEUVERS))
def test_profiles_finite_and_bounded(name):
    m = MANEUVERS[name](np.random.default_rng(1), 15.0, 2.58)
    t = np.arange(0, m.duration, 0.01)
    d = np.array([m.delta_des(tk) for tk in t])
    a = np.array([m.accel_des(tk) for tk in t])
    assert np.isfinite(d).all() and np.isfinite(a).all()
    assert np.abs(d).max() <= 0.5
    assert abs(d[0]) < 1e-6  # every run starts from straight-line driving


def test_sine_with_dwell_holds_second_peak():
    m = sine_with_dwell(np.random.default_rng(2), 15.0, 2.58)
    A = m.meta["amplitude"]
    t = np.arange(0, m.duration, 0.001)
    d = np.array([m.delta_des(tk) for tk in t])
    held = np.isclose(d, -A)
    assert 0.49 < held.sum() * 0.001 < 0.52

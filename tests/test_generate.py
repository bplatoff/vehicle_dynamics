import numpy as np

from vdyn.generate import RunSpec, simulate
from vdyn.vehicle import DT


def test_gentle_step_steer_run_is_valid():
    run = simulate(RunSpec(0, "step_steer", 12.0, "train", seed=3))
    assert run is not None
    assert np.isfinite(run.x).all() and np.isfinite(run.u).all()
    assert run.x[:, 0].min() >= 3.0
    np.testing.assert_allclose(np.diff(run.t), DT, atol=1e-9)
    assert run.x.shape[1] == 3 and run.u.shape[1] == 2

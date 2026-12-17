# Grey-Box Vehicle Dynamics Learning in JAX

Physics plus a learned correction, compared against physics alone and a pure neural
network, on predicting vehicle motion near the handling limit and at speeds outside the
training data. Ground truth comes from the CommonRoad multi-body vehicle model.

*Work in progress: data generation and the physics baseline are done; learned models next.*

## Setup

```bash
pip install -e ".[dev]"
python scripts/generate_data.py      # ~1 min on a laptop, writes data/dataset.npz
python scripts/physics_baseline.py   # fits C_f, C_r; writes results/physics_baseline.json
pytest
```

## Data

CommonRoad multi-body model (vehicle 2, BMW 320i) integrated with `scipy.solve_ivp`
(LSODA, 100 Hz samples). Seven maneuvers: step steer, ramp steer, sine with dwell,
chirp, double lane change, random smooth inputs, and braking or accelerating in a turn.
Steering amplitudes target 2–11 m/s² of lateral acceleration. A run stops early if the
car loses control (sideslip > 0.2 rad), a wheel locks or spins up (slip > 0.3), or v_x drops
below 3 m/s. Sine with dwell is capped at the amplitude the 0.4 rad/s steering-rate
limit allows (~0.08 rad), so its 0.5 s dwell survives. It runs at 16 m/s and above,
where that amplitude reaches the grip limit (peak a_y 7–10 m/s²).

| Split | Speeds | Maneuvers | Runs |
|---|---|---|---|
| train | 5–20 m/s | step, ramp, chirp, random, combined | 176 |
| val | 5–20 m/s | same | 23 |
| test A | 5–20 m/s (sine with dwell: 16–20) | sine with dwell, double lane change (held out) | 50 |
| test B | 20–30 m/s | all | 70 |

## Physics baseline

Dynamic single-track model with linear tires (`src/vdyn/physics.py`). Cornering
stiffnesses are fitted by least squares on training samples with |a_y| < 3 m/s²:
C_f ≈ 122,000 N/rad and C_r ≈ 130,000 N/rad.

Validation rollout RMSE (each window starts from the true state):

| Horizon | v_x [m/s] | v_y [m/s] | r [rad/s] |
|---|---|---|---|
| 0.1 s | 0.002 | 0.030 | 0.021 |
| 1.0 s | 0.020 | 0.055 | 0.030 |
| 3.0 s | 0.049 | 0.055 | 0.031 |

The multi-body model has a lightly damped roll/lateral-compliance mode near 5 Hz
(about 0.012 m/s RMS in v_y and 0.014 rad/s in r). A model whose only state is
(v_x, v_y, r) cannot represent it, so this sets an approximate floor on the error.

## Layout

```
src/vdyn/
  vehicle.py     parameters and multi-body state indices
  maneuvers.py   desired steering and acceleration profiles
  generate.py    ground-truth simulation and train/val/test splits
  data.py        dataset storage and rollout windows
  physics.py     bicycle model and cornering-stiffness fit
  integrate.py   RK4 and lax.scan rollouts
  evaluate.py    rollout RMSE vs horizon
scripts/         command-line entry points
tests/           unit tests
```

import matplotlib.pyplot as plt
import numpy as np
from vdyn.data import load_runs
from vdyn.vehicle import bicycle_geometry

runs = load_runs("data/dataset.npz")
L = bicycle_geometry().wheelbase

# 1. Time histories: one run of each maneuver
by_man = {}
for r in runs:
    by_man.setdefault(r.meta["maneuver"], r)

# sharey="row": one y scale per signal, tick labels only on the left column, so
# nothing spills into the neighbouring plot and maneuvers compare at a glance.
fig, axes = plt.subplots(5, len(by_man), figsize=(16, 10), sharex="col", sharey="row",
                         layout="constrained")
fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.02)
rows = [("δ [rad]", lambda r: r.u[:, 0]), ("a [m/s²]", lambda r: r.u[:, 1]),
        ("v_x [m/s]", lambda r: r.x[:, 0]), ("v_y [m/s]", lambda r: r.x[:, 1]),
        ("r [rad/s]", lambda r: r.x[:, 2])]
for j, (name, r) in enumerate(by_man.items()):
    axes[0, j].set_title(f"{name.replace('_', ' ')}\nv0={r.meta['v0']:.0f} m/s ({r.meta['split']})",
                         fontsize=9)
    for i, (label, f) in enumerate(rows):
        ax = axes[i, j]
        ax.plot(r.t, f(r), lw=1)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        if j == 0:
            ax.set_ylabel(label, fontsize=11)
    axes[-1, j].set_xlabel("t [s]", fontsize=9)

# 2. Coverage per split: speed vs lateral acceleration, and the handling diagram
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
for split in ("train", "val", "test_a", "test_b"):
    rs = [r for r in runs if r.meta["split"] == split]
    vx = np.concatenate([r.x[:, 0] for r in rs])
    ay = np.concatenate([r.lateral_accel() for r in rs])
    d = np.concatenate([r.u[:, 0] for r in rs])
    a1.scatter(vx[::20], ay[::20], s=2, label=split)
    # handling diagram: steering needed vs neutral-steer value. Linear region falls on a
    # line; where the curve bends away, the tires are saturating
    a2.scatter(ay[::20], (d - L * ay / vx**2)[::20], s=2, label=split)
a1.set(xlabel="v_x [m/s]", ylabel="a_y [m/s²]", title="State-space coverage")
a2.set(xlabel="a_y [m/s²]", ylabel="δ − L·a_y/v_x² [rad]", title="Handling diagram (understeer > 0)")
a1.legend(markerscale=5)
fig.tight_layout()
plt.show()
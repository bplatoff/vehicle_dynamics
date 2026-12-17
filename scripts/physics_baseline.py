"""Fit C_f, C_r on the training split and report the physics-only rollout error on validation."""
import argparse
import json
from pathlib import Path

from vdyn.data import load_runs
from vdyn.evaluate import error_vs_horizon, format_table
from vdyn.physics import LinearBicycle, fit_cornering_stiffness

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.npz")
    ap.add_argument("--out", default="results/physics_baseline.json")
    args = ap.parse_args()

    C_f, C_r = fit_cornering_stiffness(load_runs(args.data, "train"))
    print(f"Fitted cornering stiffness: C_f = {C_f:,.0f} N/rad, C_r = {C_r:,.0f} N/rad")
    model = LinearBicycle(C_f, C_r)
    res = error_vs_horizon(model, load_runs(args.data, "val"))
    print(format_table(res, "Physics-only rollout RMSE on validation (v_x, v_y in m/s; r in rad/s)"))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(C_f=C_f, C_r=C_r, val=res), indent=1))
    print(f"saved {args.out}")

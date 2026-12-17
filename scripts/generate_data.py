"""Generate the ground-truth dataset: python scripts/generate_data.py [--out data/dataset.npz]"""
import argparse
import time
from pathlib import Path

from vdyn.generate import generate, summarize

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dataset.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kept, dropped = generate(args.out, workers=args.workers, seed=args.seed)
    print(f"{len(kept)} runs kept, {len(dropped)} dropped (lost control < 2 s) in {time.time() - t0:.0f}s")
    for s in dropped:
        print(f"  dropped: {s.maneuver} v0={s.v0:.1f} split={s.split}")
    print(summarize(kept))

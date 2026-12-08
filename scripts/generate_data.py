"""Step 3a: simulate the training trajectories for the residual network.

    python scripts/generate_data.py                 # 500 runs, all CPU cores
    python scripts/generate_data.py --n-traj 50     # quick test
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.learning import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-traj", type=int, default=500)
    ap.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    ap.add_argument("--out", default=str(ROOT / "results" / "data" / "train_runs.npz"))
    args = ap.parse_args()

    t0 = time.time()
    runs = data.generate(args.n_traj, workers=args.workers)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    data.save(runs, args.out)
    payloads = [float(r["mp"]) for r in runs]
    print(f"{len(runs)} runs of 10 s in {time.time() - t0:.0f} s, "
          f"payload {min(payloads):.2f} to {max(payloads):.2f} kg, saved to {args.out}")


if __name__ == "__main__":
    main()

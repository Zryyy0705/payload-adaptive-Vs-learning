"""Step 5: run scenarios S1-S5 for all six controllers and 10 seeds.

    python scripts/run_experiments.py              # everything, up to 8 worker processes
    python scripts/run_experiments.py --seeds 2    # quick check

Writes results/experiments/results.csv (one row per case) and summary.csv
(mean and standard deviation over seeds).
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.scenarios import METHODS, SCENARIOS, export_networks, run_case

OUT = ROOT / "results" / "experiments"
METRICS = ["rms_ss_deg", "max_ss_deg", "rms_all_deg", "max_all_deg", "effort",
           "us_per_step", "mp_hat", "peak_deg", "jump_ratio"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    export_networks()
    jobs = [(sc, m, s) for sc in SCENARIOS for m in METHODS for s in range(args.seeds)]
    print(f"{len(jobs)} simulations of 20 s on {args.workers} processes", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(run_case, jobs, chunksize=2), 1):
            rows.append(row)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done, {time.time() - t0:.0f} s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    order = {m: i for i, m in enumerate(METHODS)}
    summary = (df.groupby(["scenario", "condition", "method"], sort=False)[METRICS]
               .agg(["mean", "std"]).reset_index())
    summary.columns = ["_".join(c).rstrip("_") for c in summary.columns]
    summary.to_csv(OUT / "summary.csv", index=False)

    pd.set_option("display.width", 140)
    table = df.pivot_table(index="method", columns=["scenario", "condition"],
                           values="rms_ss_deg", aggfunc="mean", sort=False)
    print("\nMean RMS tracking error over the last 10 s [deg]")
    print(table.loc[sorted(table.index, key=order.get)].round(4).to_string())
    print(f"\nSaved {OUT / 'results.csv'} and {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()

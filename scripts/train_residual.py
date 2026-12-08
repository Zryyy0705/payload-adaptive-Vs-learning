"""Step 3b: train the residual networks.

    python scripts/train_residual.py                      # NN-a (0 ms) and NN-h (50 ms), 3 seeds
    python scripts/train_residual.py --ablation history   # 0, 20, 50, 100, 200 ms
    python scripts/train_residual.py --ablation data      # 25, 50, 100, 200, 500 trajectories

Models go to results/models/, one line per model is appended to results/models/summary.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.learning import data
from src.learning.model import save_model
from src.learning.train import train

MODELS = ROOT / "results" / "models"


def model_path(history_ms, n_traj, seed):
    return MODELS / f"nn_h{history_ms}_n{n_traj}_s{seed}.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "results" / "data" / "train_runs.npz"))
    ap.add_argument("--ablation", choices=["history", "data"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    runs = data.load(args.data)
    if args.ablation == "history":
        jobs = [(h, len(runs)) for h in (0, 20, 50, 100, 200)]
    elif args.ablation == "data":
        jobs = [(50, n) for n in (25, 50, 100, 200, 500) if n <= len(runs)]
    else:
        jobs = [(0, len(runs)), (50, len(runs))]

    MODELS.mkdir(parents=True, exist_ok=True)
    summary_file = MODELS / "summary.csv"
    new_file = not summary_file.exists()
    with open(summary_file, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["history_ms", "n_traj", "seed", "epochs", "train_time_s",
                             "test_rms_1", "test_rms_2", "test_rms_3"])
        for history_ms, n_traj in jobs:
            for seed in args.seeds:
                print(f"history {history_ms} ms, {n_traj} trajectories, seed {seed}")
                model, s = train(runs[:n_traj], history_ms, seed=seed, epochs=args.epochs)
                save_model(model, model_path(history_ms, n_traj, seed), history_ms=history_ms,
                           n_traj=n_traj, seed=seed)
                print(f"  stopped after {s['epochs']} epochs, {s['train_time_s']:.0f} s, "
                      f"test RMS {s['test_rms_Nm'].round(3)} N m "
                      f"(target RMS {s['test_target_rms_Nm'].round(1)})")
                writer.writerow([history_ms, n_traj, seed, s["epochs"], round(s["train_time_s"], 1),
                                 *s["test_rms_Nm"].round(4)])
                f.flush()


if __name__ == "__main__":
    main()

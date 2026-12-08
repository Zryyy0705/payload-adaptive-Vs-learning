"""Run the long jobs one after another and keep a log.

Meant to be started with VS Code's Run button and left alone. Every step runs with
the same Python that started this script, and its output goes both to the screen
and to results/logs/run_all_<date-time>.txt. A failing step is reported and the
next step still runs.

    python scripts/run_all.py
"""
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("tests", ["-m", "pytest", "-q", "tests"]),
    ("comparison of six controllers", ["scripts/demo_step3.py"]),
    ("ablation: history length", ["scripts/train_residual.py", "--ablation", "history"]),
    ("ablation: amount of data", ["scripts/train_residual.py", "--ablation", "data"]),
]


def main():
    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_all_{datetime.now():%Y%m%d_%H%M}.txt"
    results = []
    with open(log_path, "w", encoding="utf-8") as log:
        def out(text):
            print(text, flush=True)
            log.write(text + "\n")
            log.flush()

        out(f"Python: {sys.executable}")
        for name, args in STEPS:
            out(f"\n===== {name} =====")
            t0 = time.time()
            proc = subprocess.Popen([sys.executable, *args], cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace")
            for line in proc.stdout:
                out(line.rstrip())
            code = proc.wait()
            minutes = (time.time() - t0) / 60
            results.append((name, code, minutes))
            out(f"----- {name}: {'OK' if code == 0 else f'FAILED (exit {code})'}, {minutes:.1f} min")

        out("\n===== summary =====")
        for name, code, minutes in results:
            out(f"{'OK    ' if code == 0 else 'FAILED'}  {minutes:6.1f} min  {name}")
        out(f"\nLog saved to {log_path}")


if __name__ == "__main__":
    main()

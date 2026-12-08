"""Run the long jobs one after another and keep a log.

Meant to be started with VS Code's Run button and left alone. Every step runs with
the same Python that started this script, and its output goes both to the screen
and to results/logs/run_all_<date-time>.txt. If a step fails, the later steps are
skipped, since each one uses the output of the one before.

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
    ("experiments S1-S5", ["scripts/run_experiments.py"]),
    ("figures and tables", ["scripts/make_figures.py"]),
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
            # -u: the child prints immediately instead of filling a buffer first
            proc = subprocess.Popen([sys.executable, "-u", *args], cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace")
            for line in proc.stdout:
                out(line.rstrip())
            code = proc.wait()
            minutes = (time.time() - t0) / 60
            results.append((name, code, minutes))
            out(f"----- {name}: {'OK' if code == 0 else f'FAILED (exit {code})'}, {minutes:.1f} min")
            if code != 0:
                break

        out("\n===== summary =====")
        for name, code, minutes in results:
            out(f"{'OK    ' if code == 0 else 'FAILED'}  {minutes:6.1f} min  {name}")
        out(f"\nLog saved to {log_path}")


if __name__ == "__main__":
    main()

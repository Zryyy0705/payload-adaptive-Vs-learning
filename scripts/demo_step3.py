"""Step 3c: all six controllers on unseen trajectories, Coulomb friction on.

Needs the models from train_residual.py (seed 0, all trajectories).

    python scripts/demo_step3.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt
from plotstyle import INK_SOFT, SERIES

from src.controllers.adaptive import SlotineLi
from src.controllers.ctc import CTC
from src.controllers.residual import ResidualCTC
from src.learning.data import HISTORY_STEP
from src.learning.model import load_model, numpy_copy
from src.model.params import RobotParams, nominal_params
from src.sim.integrator import simulate
from src.sim.trajectories import random_sinusoid
from train_residual import model_path

FIG = ROOT / "results" / "figures"
DT, T_FINAL = 1e-3, 15.0
PAYLOADS = [1.0, 2.0, 3.5]          # 3.5 kg is outside the 0-2.5 kg training range
TEST_SEED = 10_000                  # training runs use seeds 0-499


def load_net(history_ms, n_traj, seed=0):
    model, _ = load_model(model_path(history_ms, n_traj, seed))
    return numpy_copy(model), int(round(history_ms / 1000 / HISTORY_STEP))


def controllers(traj, p, plant, nets):
    (net_a, _), (net_h, H) = nets
    return {"Nominal CTC": CTC(traj, nominal_params()),
            "Adaptive": SlotineLi(traj, p, DT),
            "Adaptive + Coulomb": SlotineLi(traj, p, DT, coulomb=True),
            "CTC + NN-a": ResidualCTC(traj, net_a, 0),
            "CTC + NN-h": ResidualCTC(traj, net_h, H),
            "Oracle CTC": CTC(traj, plant)}


def main(n_traj=500):
    p = RobotParams()
    nets = (load_net(0, n_traj), load_net(50, n_traj))
    traj = random_sinusoid(np.random.default_rng(TEST_SEED), p)
    q0, dq0, _ = traj(0.0)

    rms, curves = {}, {}
    for mp in PAYLOADS:
        plant = p.with_(mp=mp)
        for name, ctrl in controllers(traj, p, plant, nets).items():
            res = simulate(ctrl, plant, q0, dq0, T_FINAL, DT)
            e = np.array([traj(t)[0] for t in res.t]) - res.q
            rms[name, mp] = np.rad2deg(np.sqrt(np.mean(e[-int(5 / DT):] ** 2)))
            curves[name, mp] = (res.t, np.rad2deg(np.linalg.norm(e, axis=1)))

    names = list(controllers(traj, p, p, nets))
    print("RMS tracking error over the last 5 s, all joints [deg], Coulomb friction on")
    print(f"{'':20s}" + "".join(f"{mp:>10.1f} kg" for mp in PAYLOADS))
    for name in names:
        print(f"{name:20s}" + "".join(f"{rms[name, mp]:13.4f}" for mp in PAYLOADS))

    FIG.mkdir(parents=True, exist_ok=True)
    plot(names, rms, curves)
    print(f"\nFigure saved in {FIG / 'step3_comparison.png'}")


def plot(names, rms, curves):
    fig, (ax_bar, ax_t) = plt.subplots(1, 2, figsize=(10.5, 3.8),
                                       gridspec_kw={"width_ratios": [1.1, 1]})
    width = 0.14
    x = np.arange(len(PAYLOADS))
    for i, (name, color) in enumerate(zip(names, SERIES)):
        values = [rms[name, mp] for mp in PAYLOADS]
        bars = ax_bar.bar(x + (i - 2.5) * width, values, width * 0.88, color=color, label=name)
        for bar, v in zip(bars, values):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, v * 1.15, f"{v:.2g}", ha="center",
                        va="bottom", fontsize=6, rotation=90, color=INK_SOFT)
    ax_bar.set_yscale("log")
    ax_bar.set_xticks(x, [f"{mp:g} kg" + ("\n(outside training)" if mp > 2.5 else "")
                          for mp in PAYLOADS])
    ax_bar.set(ylabel="RMS error, last 5 s [deg]", title="Tracking error by payload")
    ax_bar.set_ylim(top=ax_bar.get_ylim()[1] * 8)
    ax_bar.grid(axis="x", visible=False)

    mp = PAYLOADS[-1]
    for name, color in zip(names, SERIES):
        t, err = curves[name, mp]
        ax_t.semilogy(t[1:], err[1:], color=color, lw=1.1)
    ax_t.set(xlabel="Time [s]", ylabel=r"$\|e\|$ [deg]", ylim=(1e-4, 50),
             title=f"Error over time, {mp:g} kg payload")

    handles, labels = ax_bar.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(FIG / "step3_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-traj", type=int, default=500, help="which trained models to load")
    main(ap.parse_args().n_traj)

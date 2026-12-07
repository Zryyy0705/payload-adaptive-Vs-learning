"""Step 2: compare nominal CTC, Slotine-Li adaptive control and the CTC oracle
on one sinusoidal trajectory with a 2 kg payload.

Run from the repository root:  python scripts/demo_step2.py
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
from src.model.params import RobotParams, nominal_params
from src.sim.integrator import simulate
from src.sim.trajectories import random_sinusoid

FIG = ROOT / "results" / "figures"
DT, T_FINAL, MP_TRUE, SEED = 1e-3, 20.0, 2.0, 1


def main():
    p = RobotParams()
    plant = p.with_(mp=MP_TRUE, kappa_c=0.0)    # Coulomb friction off for this first look
    traj = random_sinusoid(np.random.default_rng(SEED), p)
    q0, dq0, _ = traj(0.0)

    adaptive = SlotineLi(traj, p, DT)
    controllers = [("Nominal CTC", CTC(traj, nominal_params())),
                   ("Adaptive (Slotine-Li)", adaptive),
                   ("Oracle CTC", CTC(traj, plant))]

    runs = {}
    for name, ctrl in controllers:
        res = simulate(ctrl, plant, q0, dq0, T_FINAL, DT)
        error = np.array([traj(t)[0] for t in res.t]) - res.q
        runs[name] = (res, error)

    last_5s = slice(-int(5 / DT), None)
    print(f"RMS tracking error over the last 5 s, m_p = {MP_TRUE} kg  [deg]")
    for name, (_, e) in runs.items():
        rms = np.rad2deg(np.sqrt(np.mean(e[last_5s] ** 2, axis=0)))
        print(f"  {name:24s} joint 1-3: {np.round(rms, 4)}")
    theta = np.array(adaptive.theta_log)
    print(f"\nFinal estimate: m_p = {theta[-1, 0]:.3f} kg (true {MP_TRUE}), "
          f"B = {np.round(theta[-1, 1:], 2)} (true {np.round(plant.B, 2)})")

    FIG.mkdir(parents=True, exist_ok=True)
    plot(runs, theta, plant)
    print(f"\nFigure saved in {FIG / 'step2_classical.png'}")


def plot(runs, theta, plant):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.0))
    ax_err, ax_q3, ax_mp, ax_B = axes.ravel()

    for (name, (res, e)), color in zip(runs.items(), SERIES):
        ax_err.semilogy(res.t[1:], np.rad2deg(np.linalg.norm(e[1:], axis=1)), color=color,
                        lw=1.2, label=name)
        ax_q3.plot(res.t, np.rad2deg(e[:, 2]), color=color, lw=1.2, label=name)
    ax_err.set(xlabel="Time [s]", ylabel=r"$\|e\|$ [deg]", title="Tracking error, all joints",
              ylim=(1e-5, 50))
    ax_q3.axhline(0, color=INK_SOFT, lw=0.6)
    ax_q3.set(xlabel="Time [s]", ylabel=r"$e_3$ [deg]", title="Elbow error")

    t = runs["Adaptive (Slotine-Li)"][0].t
    ax_mp.axhline(MP_TRUE, color=INK_SOFT, lw=1, ls="--")
    ax_mp.text(0.3, MP_TRUE + 0.4, f"true value {MP_TRUE:g} kg", color=INK_SOFT, fontsize=8)
    ax_mp.plot(t, theta[:, 0], color=SERIES[1])
    ax_mp.set(xlabel="Time [s]", ylabel=r"$\hat m_p$ [kg]", title="Payload estimate",
              ylim=(0, MP_TRUE * 1.4))

    # end labels, pushed apart vertically when the curves finish close together
    ends = theta[-1, 1:]
    label_y = ends.copy()
    order = np.argsort(ends)
    for a, b in zip(order[:-1], order[1:]):
        label_y[b] = max(label_y[b], label_y[a] + 0.7)
    for j, color in enumerate(SERIES):
        ax_B.axhline(plant.B[j], color=color, lw=0.8, ls="--")
        ax_B.plot(t, theta[:, 1 + j], color=color)
        ax_B.plot(t[-1], ends[j], "o", color=color, ms=3)
        ax_B.annotate(f"$\\hat B_{j + 1}$", (t[-1], label_y[j]), xytext=(5, 0),
                      textcoords="offset points", va="center", fontsize=8, fontweight="bold")
    ax_B.set(xlabel="Time [s]", ylabel=r"$\hat B$ [N m s/rad]",
             title="Viscous friction estimates (dashed = true)", xlim=(0, t[-1] * 1.08))

    handles, labels = ax_err.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    fig.savefig(FIG / "step2_classical.png")
    plt.close(fig)


if __name__ == "__main__":
    main()

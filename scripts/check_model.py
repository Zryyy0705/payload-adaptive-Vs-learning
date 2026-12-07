"""Step 1 sanity check: run the model, print key numbers, save figures.

Usage (from repository root):
    python scripts/check_model.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.dynamics import energy, gravity, mass_matrix  # noqa: E402
from src.model.kinematics import joint_points  # noqa: E402
from src.model.params import RobotParams  # noqa: E402
from src.sim.integrator import simulate  # noqa: E402

FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
P = RobotParams()


def print_summary():
    print("=== Parameters (joint side) ===")
    print(f"Jr  = {np.round(P.Jr, 3)} kg m^2")
    print(f"B   = {np.round(P.B, 3)} N m s/rad")
    print(f"Fc  = {np.round(P.Fc, 3)} N m")
    print("\n=== Gravity torque, arm straight & horizontal ===")
    for mp in (0.0, 2.5, 4.0):
        g = gravity(np.zeros(3), P.with_(mp=mp))
        print(f"m_p = {mp:3.1f} kg -> g2 = {g[1]:6.2f} N m, g3 = {g[2]:6.2f} N m")
    print("\n=== Inertia matrix at q = 0 ===")
    for mp in (0.0, 4.0):
        print(f"m_p = {mp} kg:\n{np.round(mass_matrix(np.zeros(3), P.with_(mp=mp)), 3)}")


def fig_energy():
    """Free motion without torque/friction: energy must stay constant."""
    q0, dq0 = np.array([0.3, 0.2, -0.5]), np.array([1.0, -0.5, 0.8])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for label, p in [("no friction", P.with_(mp=2.0, B=np.zeros(3), kappa_c=0.0)),
                     ("with friction", P.with_(mp=2.0))]:
        res = simulate(lambda t, q, dq: np.zeros(3), p, q0, dq0, 3.0, saturation=False)
        E = np.array([energy(q, dq, p) for q, dq in zip(res.q, res.dq)])
        ax[0].plot(res.t, E, label=label)
        if label == "no friction":
            ax[1].semilogy(res.t[1:], np.abs(E[1:] - E[0]) / abs(E[0]) + 1e-18)
    ax[0].set(xlabel="t [s]", ylabel="E [J]", title="Total energy (free motion)")
    ax[0].legend()
    ax[1].set(xlabel="t [s]", ylabel="|E - E0| / |E0|", title="Energy drift, RK4 dt = 1 ms")
    fig.tight_layout()
    fig.savefig(FIG / "step1_energy.png", dpi=150)
    plt.close(fig)


def fig_gravity_vs_payload():
    """Gravity torque at shoulder/elbow vs shoulder angle for several payloads."""
    q2 = np.linspace(-np.pi / 4, 5 * np.pi / 4, 200)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for mp in (0.0, 1.0, 2.5, 4.0):
        p = P.with_(mp=mp)
        G = np.array([gravity(np.array([0.0, a, 0.0]), p) for a in q2])
        ax[0].plot(np.rad2deg(q2), G[:, 1], label=f"$m_p$={mp} kg")
        ax[1].plot(np.rad2deg(q2), G[:, 2], label=f"$m_p$={mp} kg")
    for a, j in zip(ax, (2, 3)):
        a.set(xlabel="$q_2$ [deg] ($q_3$ = 0)", ylabel=f"$g_{j}$ [N m]",
              title=f"Gravity torque, joint {j}")
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "step1_gravity_vs_payload.png", dpi=150)
    plt.close(fig)


def fig_poses():
    """3D drawing of a few configurations (check of kinematics and joint conventions)."""
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    poses = {"q=0 (horizontal, straight)": [0, 0, 0],
             "q2=90 deg (vertical)": [0, np.pi / 2, 0],
             "elbow bent": [np.pi / 4, np.pi / 6, -np.pi / 2]}
    for name, q in poses.items():
        pts = joint_points(np.array(q, float), P)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", label=name)
    ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]", xlim=(-1, 1), ylim=(-1, 1),
           zlim=(0, 1.6))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "step1_poses.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print_summary()
    fig_energy()
    fig_gravity_vs_payload()
    fig_poses()
    print(f"\nFigures saved to {FIG}")

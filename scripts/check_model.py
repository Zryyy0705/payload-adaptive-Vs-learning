"""Step 1: print the main model numbers and draw the model check figures.

Run from the repository root:  python scripts/check_model.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt
from plotstyle import AXIS, GRID, INK, INK_SOFT, PAYLOAD_RAMP, SERIES, label_line_end

from src.model.dynamics import energy, gravity, mass_matrix
from src.model.kinematics import joint_points
from src.model.params import RobotParams
from src.sim.integrator import simulate

FIG = ROOT / "results" / "figures"
P = RobotParams()


def print_summary():
    print("Joint-side parameters")
    print(f"  Jr = {np.round(P.Jr, 3)} kg m^2")
    print(f"  B  = {np.round(P.B, 3)} N m s/rad")
    print(f"  Fc = {np.round(P.Fc, 3)} N m")
    print("\nGravity torque with the arm straight and horizontal")
    for mp in (0.0, 2.5, 4.0):
        g = gravity(np.zeros(3), P.with_(mp=mp))
        print(f"  m_p = {mp:3.1f} kg: g2 = {g[1]:6.2f} N m, g3 = {g[2]:6.2f} N m")
    print("\nInertia matrix at q = 0")
    for mp in (0.0, 4.0):
        print(f"  m_p = {mp} kg\n{np.round(mass_matrix(np.zeros(3), P.with_(mp=mp)), 3)}")


def plot_energy():
    """Free motion with zero torque: energy stays constant without friction and falls with it."""
    q0, dq0 = [0.3, 0.2, -0.5], [1.0, -0.5, 0.8]
    fig, (ax_e, ax_drift) = plt.subplots(1, 2, figsize=(8.5, 3.0))
    cases = [("No friction", P.with_(mp=2.0, B=np.zeros(3), kappa_c=0.0)),
             ("With friction", P.with_(mp=2.0))]
    for (name, p), color in zip(cases, SERIES):
        res = simulate(lambda t, q, dq: np.zeros(3), p, q0, dq0, 3.0, saturation=False)
        E = np.array([energy(q, dq, p) for q, dq in zip(res.q, res.dq)])
        ax_e.plot(res.t, E, color=color, label=name)
        label_line_end(ax_e, res.t, E, name, color)
        if name == "No friction":
            drift = np.abs(E - E[0]) / abs(E[0])
            ax_drift.semilogy(res.t[1:], drift[1:] + 1e-18, color=color, lw=1.2)
    ax_e.set(xlabel="Time [s]", ylabel="Total energy [J]", xlim=(0, 3.7),
             title="Energy in free motion, $m_p$ = 2 kg")
    ax_e.legend(loc="center right", bbox_to_anchor=(1.0, 0.45))
    ax_drift.set(xlabel="Time [s]", ylabel=r"$|E - E_0|\,/\,|E_0|$",
                 title="Relative energy drift, RK4 at 1 ms")
    fig.tight_layout()
    fig.savefig(FIG / "step1_energy.png")
    plt.close(fig)


def plot_gravity_vs_payload():
    q2 = np.linspace(-np.pi / 4, 5 * np.pi / 4, 300)
    payloads = (0.0, 1.0, 2.5, 4.0)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
    for mp, color in zip(payloads, PAYLOAD_RAMP):
        G = np.array([gravity(np.array([0.0, a, 0.0]), P.with_(mp=mp)) for a in q2])
        for ax, joint in zip(axes, (1, 2)):
            ax.plot(np.rad2deg(q2), G[:, joint], color=color, label=f"{mp:g} kg")
    for ax, joint in zip(axes, (2, 3)):
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(90, color=GRID, lw=0.8, ls="--")
        ax.text(92, ax.get_ylim()[1] * 0.85, "arm vertical", color=INK_SOFT, fontsize=7)
        ax.set(xlabel=r"$q_2$ [deg], forearm straight ($q_3 = 0$)", ylabel=f"$g_{joint}$ [N m]",
               title=f"Gravity torque at joint {joint}")
    axes[0].legend(title="Payload", loc="upper right", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "step1_gravity_vs_payload.png")
    plt.close(fig)


def draw_cylinder(ax, radius, height, color, n=40):
    theta = np.linspace(0, 2 * np.pi, n)
    z = np.array([0.0, height])
    T, Z = np.meshgrid(theta, z)
    ax.plot_surface(radius * np.cos(T), radius * np.sin(T), Z, color=color, alpha=0.35,
                    linewidth=0, shade=False)
    ax.plot(radius * np.cos(theta), radius * np.sin(theta), height, color=AXIS, lw=0.8)


def draw_arm(ax, q, color, name, label_offset=(0.03, 0.03, 0.06)):
    pts = joint_points(np.asarray(q, dtype=float), P)
    arm = pts[1:]                                   # shoulder, elbow, wrist
    ax.plot(*arm.T, color=color, lw=4, solid_capstyle="round", zorder=5)
    ax.scatter(*arm[:-1].T, s=36, color="white", edgecolors=color, linewidths=1.6, zorder=6)
    ax.scatter(*arm[-1], s=90, marker="s", color=color, edgecolors=INK, linewidths=0.6, zorder=7)
    # shadow on the floor helps to read depth
    ax.plot(arm[:, 0], arm[:, 1], np.zeros(len(arm)), color=color, lw=1, ls=":", alpha=0.7)
    ax.text(*(arm[-1] + np.asarray(label_offset)), name, fontsize=8, color=INK, fontweight="bold")


def plot_poses():
    """The arm in three poses, to check the kinematics and the joint convention."""
    fig = plt.figure(figsize=(6.5, 5.5))
    ax = fig.add_subplot(projection="3d")
    floor = np.linspace(-1.0, 1.0, 9)
    for v in floor:
        ax.plot([v, v], [-1, 1], 0, color=GRID, lw=0.6)
        ax.plot([-1, 1], [v, v], 0, color=GRID, lw=0.6)
    draw_cylinder(ax, 0.09, P.d1, AXIS)

    # (name, joint angles, where to put the label relative to the payload)
    poses = [("q = (0, 0, 0)", [0.0, 0.0, 0.0], (0.03, 0.0, -0.15)),
             ("q = (0, 90, 0) deg", [0.0, np.pi / 2, 0.0], (0.03, 0.03, 0.06)),
             ("q = (45, 30, -90) deg", [np.pi / 4, np.pi / 6, -np.pi / 2], (-0.15, 0.05, 0.12))]
    for (name, q, offset), color in zip(poses, SERIES):
        draw_arm(ax, q, color, name, offset)

    ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(0, 1.6), xlabel="x [m]", ylabel="y [m]",
           zlabel="z [m]")
    ax.set_box_aspect((2, 2, 1.6))
    ax.view_init(elev=22, azim=-60)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"]["color"] = GRID
    ax.set_title("Elbow arm (PUMA 560 dimensions), square = payload", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "step1_poses.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    print_summary()
    plot_energy()
    plot_gravity_vs_payload()
    plot_poses()
    print(f"\nFigures saved in {FIG}")

"""Forward kinematics of the elbow RRR manipulator (standard DH, Spong)."""
import numpy as np

from .params import RobotParams


def dh(theta, d, a, alpha):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def frames(q, p: RobotParams, d1: float = 0.0):
    """Return [T01, T02, T03]."""
    A1 = dh(q[0], d1, 0.0, np.pi / 2)
    A2 = dh(q[1], 0.0, p.a2, 0.0)
    A3 = dh(q[2], 0.0, p.a3, 0.0)
    T1 = A1
    T2 = T1 @ A2
    T3 = T2 @ A3
    return [T1, T2, T3]


def ee_position(q, p: RobotParams, d1: float = 0.0):
    return frames(q, p, d1)[2][:3, 3]


def com_positions(q, p: RobotParams, d1: float = 0.0):
    """CoM of link 2 and link 3 (CoM lies on the link x-axis, measured from the joint)."""
    _, T2, T3 = frames(q, p, d1)
    pc2 = T2 @ np.array([-(p.a2 - p.lc2), 0, 0, 1])
    pc3 = T3 @ np.array([-(p.a3 - p.lc3), 0, 0, 1])
    return pc2[:3], pc3[:3]


def joint_points(q, p: RobotParams, d1: float | None = None):
    """Points base, shoulder, elbow, end-effector for plotting (uses p.d1 by default)."""
    d1 = p.d1 if d1 is None else d1
    T1, T2, T3 = frames(q, p, d1)
    return np.array([[0.0, 0.0, 0.0], T1[:3, 3], T2[:3, 3], T3[:3, 3]])

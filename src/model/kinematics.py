"""Forward kinematics with standard DH parameters (Spong's elbow manipulator)."""
import numpy as np


def dh(theta, d, a, alpha):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def frames(q, p, d1=0.0):
    """T01, T02, T03."""
    T1 = dh(q[0], d1, 0.0, np.pi / 2)
    T2 = T1 @ dh(q[1], 0.0, p.a2, 0.0)
    T3 = T2 @ dh(q[2], 0.0, p.a3, 0.0)
    return T1, T2, T3


def ee_position(q, p, d1=0.0):
    return frames(q, p, d1)[2][:3, 3]


def com_positions(q, p, d1=0.0):
    # frames 2 and 3 sit at the far end of their link, so the CoM is behind them on x
    _, T2, T3 = frames(q, p, d1)
    pc2 = T2 @ np.array([p.lc2 - p.a2, 0.0, 0.0, 1.0])
    pc3 = T3 @ np.array([p.lc3 - p.a3, 0.0, 0.0, 1.0])
    return pc2[:3], pc3[:3]


def joint_points(q, p, d1=None):
    """Base, shoulder, elbow and end-effector positions for drawing the arm."""
    d1 = p.d1 if d1 is None else d1
    T1, T2, T3 = frames(q, p, d1)
    return np.array([[0.0, 0.0, 0.0], T1[:3, 3], T2[:3, 3], T3[:3, 3]])

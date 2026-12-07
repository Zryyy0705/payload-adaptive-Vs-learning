"""Computed-torque control with whatever model the controller is given.

Give it nominal_params() for the baseline (no payload, no friction) or the plant's
own parameters for the oracle that knows m_p and B.
"""
import numpy as np

from ..model.dynamics import dynamics_terms, friction

# omega_n = 10 rad/s, zeta = 1 for the error dynamics ddot(e) + Kv dot(e) + Kp e = 0
KP_DEFAULT = np.full(3, 100.0)
KV_DEFAULT = np.full(3, 20.0)


class CTC:
    def __init__(self, traj, model, Kp=KP_DEFAULT, Kv=KV_DEFAULT):
        self.traj, self.model = traj, model
        self.Kp, self.Kv = np.asarray(Kp, dtype=float), np.asarray(Kv, dtype=float)

    def __call__(self, t, q, dq):
        qd, dqd, ddqd = self.traj(t)
        e, de = qd - q, dqd - dq
        M, C, g = dynamics_terms(q, dq, self.model, self.model.mp)
        return M @ (ddqd + self.Kv * de + self.Kp * e) + C @ dq + g + friction(dq, self.model)

"""Slotine-Li adaptive control, estimating theta = [m_p, B1, B2, B3].

    dq_r = dq_d + Lambda e,      s = dq - dq_r
    tau  = M0 ddq_r + C0 dq_r + g0 + Y_r theta_hat - K_D s
    theta_hat' = Proj(-Gamma Y_r^T s)

The estimate is clipped to a box. Coulomb friction is not in the model, so without
the box the estimates can drift, and a negative mass makes no physical sense anyway.
"""
import numpy as np

from ..model.dynamics import dynamics_terms, regressor_ref
from ..model.params import nominal_params

LAMBDA_DEFAULT = np.full(3, 10.0)               # same error poles as the CTC gains
KD_DEFAULT = np.array([30.0, 45.0, 7.0])        # about Lambda * diag(M0), tuned by hand
GAMMA_DEFAULT = np.array([2.0, 50.0, 50.0, 50.0])
THETA_MIN = np.zeros(4)
THETA_MAX = np.array([6.0, 20.0, 20.0, 20.0])


class SlotineLi:
    def __init__(self, traj, p, dt, Lambda=LAMBDA_DEFAULT, KD=KD_DEFAULT,
                 Gamma=GAMMA_DEFAULT, theta0=None):
        self.traj, self.dt = traj, dt
        self.nominal = nominal_params(p)
        self.Lambda = np.asarray(Lambda, dtype=float)
        self.KD = np.asarray(KD, dtype=float)
        self.Gamma = np.asarray(Gamma, dtype=float)
        self.theta = np.zeros(4) if theta0 is None else np.array(theta0, dtype=float)
        self.theta_log = []

    def __call__(self, t, q, dq):
        qd, dqd, ddqd = self.traj(t)
        e, de = qd - q, dqd - dq
        dq_r = dqd + self.Lambda * e
        ddq_r = ddqd + self.Lambda * de
        s = dq - dq_r

        M0, C0, g0 = dynamics_terms(q, dq, self.nominal, 0.0)
        Y = regressor_ref(q, dq, dq_r, ddq_r, self.nominal)
        tau = M0 @ ddq_r + C0 @ dq_r + g0 + Y @ self.theta - self.KD * s

        self.theta_log.append(self.theta.copy())
        # Euler step of the update law at the control rate, then project onto the box
        self.theta = np.clip(self.theta - self.dt * self.Gamma * (Y.T @ s), THETA_MIN, THETA_MAX)
        return tau

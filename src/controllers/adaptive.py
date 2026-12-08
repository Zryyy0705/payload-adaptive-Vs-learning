"""Slotine-Li adaptive control.

    dq_r = dq_d + Lambda e,      s = dq - dq_r
    tau  = M0 ddq_r + C0 dq_r + g0 + Y theta_hat - K_D s
    theta_hat' = Proj(-Gamma Y^T s)

Default parameters: theta = [m_p, B1, B2, B3].
With coulomb=True three more are estimated, theta = [m_p, B1..B3, Fc1..Fc3], and Y
gets the columns diag(tanh(dq / eps)). Coulomb friction depends on the measured
velocity only, so it enters Y as a known function and the Lyapunov argument is
unchanged.

The estimate is clipped to a box: the parameters are physical (no negative mass or
friction), and the box keeps them bounded when part of the dynamics is unmodelled.
"""
import numpy as np

from ..model.dynamics import dynamics_terms, regressor_ref
from ..model.params import nominal_params

LAMBDA_DEFAULT = np.full(3, 10.0)               # same error poles as the CTC gains
KD_DEFAULT = np.array([30.0, 45.0, 7.0])        # about Lambda * diag(M0), tuned by hand
GAMMA_DEFAULT = np.array([2.0, 50.0, 50.0, 50.0])
GAMMA_COULOMB = np.array([50.0, 50.0, 50.0])
THETA_MIN = np.zeros(7)
THETA_MAX = np.array([6.0, 20.0, 20.0, 20.0, 50.0, 50.0, 50.0])


class SlotineLi:
    def __init__(self, traj, p, dt, Lambda=LAMBDA_DEFAULT, KD=KD_DEFAULT,
                 Gamma=None, theta0=None, coulomb=False):
        self.traj, self.dt, self.coulomb = traj, dt, coulomb
        self.nominal = nominal_params(p)
        self.eps = p.eps                            # shape of the friction curve is known
        n = 7 if coulomb else 4
        if Gamma is None:
            Gamma = np.r_[GAMMA_DEFAULT, GAMMA_COULOMB] if coulomb else GAMMA_DEFAULT
        self.Lambda = np.asarray(Lambda, dtype=float)
        self.KD = np.asarray(KD, dtype=float)
        self.Gamma = np.asarray(Gamma, dtype=float)
        self.theta = np.zeros(n) if theta0 is None else np.array(theta0, dtype=float)
        self.theta_min, self.theta_max = THETA_MIN[:n], THETA_MAX[:n]
        self.theta_log = []

    def __call__(self, t, q, dq):
        qd, dqd, ddqd = self.traj(t)
        e, de = qd - q, dqd - dq
        dq_r = dqd + self.Lambda * e
        ddq_r = ddqd + self.Lambda * de
        s = dq - dq_r

        M0, C0, g0 = dynamics_terms(q, dq, self.nominal, 0.0)
        Y = regressor_ref(q, dq, dq_r, ddq_r, self.nominal)
        if self.coulomb:
            Y = np.hstack([Y, np.diag(np.tanh(dq / self.eps))])
        tau = M0 @ ddq_r + C0 @ dq_r + g0 + Y @ self.theta - self.KD * s

        self.theta_log.append(self.theta.copy())
        # Euler step of the update law at the control rate, then project onto the box
        self.theta = np.clip(self.theta - self.dt * self.Gamma * (Y.T @ s),
                             self.theta_min, self.theta_max)
        return tau

"""Computed torque with a learned correction:

    tau = M0 a + C0 dq + g0 + net(q_d, dq_d, ddq_d, history),   a = ddq_d + Kv de + Kp e

Kp and Kv are the same as in the plain CTC, so any difference comes from the network.

The network was trained on the measured (q, dq, ddq). In the loop its current-time
input is the reference (q_d, dq_d, ddq_d) instead, so that part of the correction
is pure feedforward. Feeding it the commanded acceleration a made the
no-history network unstable once Coulomb friction was on: a contains the
feedback terms, so the network's error went straight back into its own input.
Feedback information reaches the network only through the history of past
residual torques.
"""
from collections import deque

import numpy as np

from ..learning.data import HISTORY_STEP, STORE_EVERY, features, nominal_torque
from ..model.dynamics import dynamics_terms
from ..model.params import nominal_params
from .ctc import KP_DEFAULT, KV_DEFAULT


class ResidualCTC:
    def __init__(self, traj, correction, history_samples, Kp=KP_DEFAULT, Kv=KV_DEFAULT):
        """correction: callable x -> torque (NumpyMLP, or the exact residual in tests)."""
        self.traj, self.correction, self.H = traj, correction, history_samples
        self.Kp, self.Kv = np.asarray(Kp, dtype=float), np.asarray(Kv, dtype=float)
        self.nominal = nominal_params()
        self.window = deque(maxlen=history_samples)     # rows of (q, dq, residual)
        self.last = None                                # (q, dq, tau) at the previous 5 ms tick
        self.step = 0

    def __call__(self, t, q, dq):
        qd, dqd, ddqd = self.traj(t)
        a = ddqd + self.Kv * (dqd - dq) + self.Kp * (qd - q)
        M0, C0, g0 = dynamics_terms(q, dq, self.nominal, 0.0)
        tau_ctc = M0 @ a + C0 @ dq + g0

        tick = self.step % STORE_EVERY == 0
        if self.H and tick and self.last is not None:
            # residual over the 5 ms that just ended, computed as in the training data
            q_prev, dq_prev, tau_prev = self.last
            ddq = (dq - dq_prev) / HISTORY_STEP
            resid = tau_prev - nominal_torque(q_prev, dq_prev, ddq, self.nominal)
            self.window.append(np.concatenate([q_prev, dq_prev, resid]))
        if self.H and not self.window:
            # no history yet: pretend the arm sat here with nothing unexplained
            for _ in range(self.H):
                self.window.append(np.concatenate([q, dq, np.zeros(3)]))

        if self.H:
            hist = np.array(self.window)
            x = features(qd, dqd, ddqd, hist[:, :3], hist[:, 3:6], hist[:, 6:])
        else:
            x = np.concatenate([qd, dqd, ddqd])
        tau = tau_ctc + self.correction(x)

        if self.H and tick:
            # the plant saturates the torque, and the training data logged the saturated value
            self.last = (q.copy(), dq.copy(), np.clip(tau, -self.nominal.tau_max, self.nominal.tau_max))
        self.step += 1
        return tau

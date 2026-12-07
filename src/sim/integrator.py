"""Fixed-step simulation. The controller runs every step and its torque is held
constant during the step (zero-order hold), like a digital controller at 1 kHz."""
from dataclasses import dataclass

import numpy as np

from ..model.dynamics import forward_dynamics


def rk4_step(q, dq, tau, p, dt):
    def f(q_, dq_):
        return dq_, forward_dynamics(q_, dq_, tau, p)

    k1q, k1v = f(q, dq)
    k2q, k2v = f(q + 0.5 * dt * k1q, dq + 0.5 * dt * k1v)
    k3q, k3v = f(q + 0.5 * dt * k2q, dq + 0.5 * dt * k2v)
    k4q, k4v = f(q + dt * k3q, dq + dt * k3v)
    return (q + dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q),
            dq + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))


@dataclass
class SimResult:
    t: np.ndarray       # (N,)
    q: np.ndarray       # (N, 3)
    dq: np.ndarray      # (N, 3)
    tau: np.ndarray     # (N, 3), after saturation


def simulate(controller, p, q0, dq0, t_final, dt=1e-3, payload=None, saturation=True):
    """Run controller(t, q, dq) -> tau on plant p.

    payload is an optional function t -> m_p, used when the load changes during
    the run (scenario S3).
    """
    n = int(round(t_final / dt)) + 1
    t = np.arange(n) * dt
    Q, DQ, TAU = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    q, dq = np.array(q0, dtype=float), np.array(dq0, dtype=float)
    for k in range(n):
        if payload is not None:
            p = p.with_(mp=payload(t[k]))
        tau = np.asarray(controller(t[k], q, dq), dtype=float)
        if saturation:
            tau = np.clip(tau, -p.tau_max, p.tau_max)
        Q[k], DQ[k], TAU[k] = q, dq, tau
        if k < n - 1:
            q, dq = rk4_step(q, dq, tau, p, dt)
    return SimResult(t, Q, DQ, TAU)

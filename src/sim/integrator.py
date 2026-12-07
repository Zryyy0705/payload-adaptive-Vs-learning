"""Fixed-step simulation of the manipulator with a discrete-time controller (ZOH)."""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..model.dynamics import forward_dynamics
from ..model.params import RobotParams


def saturate(tau, tau_max):
    return np.clip(tau, -tau_max, tau_max)


def rk4_step(q, dq, tau, p: RobotParams, dt: float):
    """One RK4 step of x = [q, dq] with torque held constant over the step."""
    def f(qq, dd):
        return dd, forward_dynamics(qq, dd, tau, p)

    k1q, k1v = f(q, dq)
    k2q, k2v = f(q + 0.5 * dt * k1q, dq + 0.5 * dt * k1v)
    k3q, k3v = f(q + 0.5 * dt * k2q, dq + 0.5 * dt * k2v)
    k4q, k4v = f(q + dt * k3q, dq + dt * k3v)
    q_next = q + dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
    dq_next = dq + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return q_next, dq_next


@dataclass
class SimResult:
    t: np.ndarray        # (N,)
    q: np.ndarray        # (N, 3)
    dq: np.ndarray       # (N, 3)
    tau: np.ndarray      # (N, 3) applied (saturated) torque


def simulate(controller: Callable, p: RobotParams, q0, dq0, t_final: float,
             dt: float = 1e-3, payload: Callable[[float], float] | None = None,
             saturation: bool = True) -> SimResult:
    """Simulate the plant p under controller(t, q, dq) -> tau.

    payload: optional function t -> m_p to change the payload during the run (scenario S3).
    """
    n = int(round(t_final / dt)) + 1
    t = np.arange(n) * dt
    Q, DQ, TAU = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    q, dq = np.asarray(q0, float).copy(), np.asarray(dq0, float).copy()
    for k in range(n):
        if payload is not None:
            p = p.with_(mp=payload(t[k]))
        tau = np.asarray(controller(t[k], q, dq), float)
        if saturation:
            tau = saturate(tau, p.tau_max)
        Q[k], DQ[k], TAU[k] = q, dq, tau
        if k < n - 1:
            q, dq = rk4_step(q, dq, tau, p, dt)
    return SimResult(t, Q, DQ, TAU)

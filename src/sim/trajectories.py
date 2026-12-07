"""Joint-space references. Each trajectory is called as traj(t) -> (q_d, dq_d, ddq_d)."""
from dataclasses import dataclass

import numpy as np


@dataclass
class SinusoidTrajectory:
    """q_d,i(t) = q0_i + sum_k A_ik sin(w_ik t + phi_ik)."""
    q0: np.ndarray      # (3,)
    A: np.ndarray       # (3, K)
    w: np.ndarray       # (3, K), rad/s
    phi: np.ndarray     # (3, K)

    def __call__(self, t):
        arg = self.w * t + self.phi
        qd = self.q0 + np.sum(self.A * np.sin(arg), axis=1)
        dqd = np.sum(self.A * self.w * np.cos(arg), axis=1)
        ddqd = -np.sum(self.A * self.w**2 * np.sin(arg), axis=1)
        return qd, dqd, ddqd


def random_sinusoid(rng, p, n_harmonics=3, w_range=(0.3, 1.5), amp_range=(0.3, 0.8)):
    # Centre the motion in front of the robot with the elbow bent. The payload then has
    # a lever arm on every joint and the arm never passes through the straight pose.
    q0 = rng.uniform(np.deg2rad([-60.0, 10.0, -110.0]), np.deg2rad([60.0, 60.0, -50.0]))
    amp = rng.uniform(*amp_range, size=3)
    amp = np.minimum(amp, 0.9 * np.minimum(q0 - p.q_min, p.q_max - q0))
    A = amp[:, None] * rng.dirichlet(np.ones(n_harmonics), size=3)
    w = rng.uniform(*w_range, size=(3, n_harmonics))
    phi = rng.uniform(0.0, 2 * np.pi, size=(3, n_harmonics))
    return SinusoidTrajectory(q0, A, w, phi)


@dataclass
class QuinticTrajectory:
    """Pick-and-place: quintic moves between via points, holding each point for dwell_time."""
    points: np.ndarray      # (N, 3)
    move_time: float = 2.0
    dwell_time: float = 1.0

    @property
    def duration(self):
        return (len(self.points) - 1) * (self.move_time + self.dwell_time)

    def __call__(self, t):
        period = self.move_time + self.dwell_time
        seg = min(int(t // period), len(self.points) - 2)
        qa, qb = self.points[seg], self.points[seg + 1]
        # clipping s to 1 holds the point, the quintic's velocity and acceleration are zero there
        s = np.clip((t - seg * period) / self.move_time, 0.0, 1.0)
        T = self.move_time
        pos = 10 * s**3 - 15 * s**4 + 6 * s**5
        vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
        acc = (60 * s - 180 * s**2 + 120 * s**3) / T**2
        return qa + pos * (qb - qa), vel * (qb - qa), acc * (qb - qa)


def random_pick_and_place(rng, n_points=5, move_time=2.0, dwell_time=1.0):
    lo, hi = np.deg2rad([-90.0, 0.0, -120.0]), np.deg2rad([90.0, 70.0, -40.0])
    return QuinticTrajectory(rng.uniform(lo, hi, size=(n_points, 3)), move_time, dwell_time)

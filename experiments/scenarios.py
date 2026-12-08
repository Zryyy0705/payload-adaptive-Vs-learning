"""Test scenarios S1-S5 and the code that runs one (scenario, method, seed) case.

Every case uses an unseen test trajectory (seeds from 10 000 on; training used 0-499),
Coulomb friction on, and the networks trained with seed `seed % 3`, so the spread over
seeds contains both trajectory and training variation.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.controllers.adaptive import SlotineLi
from src.controllers.ctc import CTC
from src.controllers.residual import ResidualCTC
from src.learning.data import HISTORY_STEP
from src.learning.numpy_mlp import NumpyMLP
from src.model.params import RobotParams, nominal_params
from src.sim.integrator import simulate
from src.sim.trajectories import random_pick_and_place, random_sinusoid

ROOT = Path(__file__).resolve().parents[1]
DT = 1e-3
T_FINAL = 20.0
STEADY_WINDOW = 10.0            # metrics "ss" use the last 10 s
TEST_SEED0 = 10_000
METHODS = ["Nominal CTC", "Adaptive", "Adaptive + Coulomb", "CTC + NN-a", "CTC + NN-h",
           "Oracle CTC"]
HISTORY_MS = 50
N_TRAJ = 500


@dataclass(frozen=True)
class Scenario:
    id: str                     # S1 .. S5
    name: str                   # condition label used in tables and plots
    mp: float                   # payload at the start
    mp_after: float | None = None   # payload after switch_time (S3)
    switch_time: float = 10.0
    sigma_q: float = 0.0        # measurement noise std, rad
    sigma_dq: float = 0.0       # rad/s
    pick_and_place: bool = False


NOISE_LOW = (0.5e-3, 5e-3)
NOISE_HIGH = (2e-3, 20e-3)

SCENARIOS = [
    Scenario("S1", "0.5 kg", 0.5),
    Scenario("S1", "1.5 kg", 1.5),
    Scenario("S1", "2.5 kg", 2.5),
    Scenario("S2", "3.0 kg", 3.0),
    Scenario("S2", "4.0 kg", 4.0),
    Scenario("S3", "pick up 0 -> 2.5 kg", 0.0, mp_after=2.5),
    Scenario("S3", "drop 2.5 -> 0 kg", 2.5, mp_after=0.0),
    Scenario("S4", "no noise", 2.0),
    Scenario("S4", "low noise", 2.0, sigma_q=NOISE_LOW[0], sigma_dq=NOISE_LOW[1]),
    Scenario("S4", "high noise", 2.0, sigma_q=NOISE_HIGH[0], sigma_dq=NOISE_HIGH[1]),
    Scenario("S5", "pick and place", 2.0, pick_and_place=True),
]

MODEL_DIR = ROOT / "results" / "models"
_nets = {}


def network_path(history_ms, seed):
    return MODEL_DIR / f"nn_h{history_ms}_n{N_TRAJ}_s{seed}.npz"


def export_networks():
    """Write a NumPy copy (.npz) of every network the experiments use.

    Run once in the main process before starting workers, so the workers never
    import torch.
    """
    from src.learning.model import load_model, numpy_copy
    for history_ms in (0, HISTORY_MS):
        for seed in range(3):
            npz = network_path(history_ms, seed)
            pt = npz.with_suffix(".pt")
            if not npz.exists() or npz.stat().st_mtime < pt.stat().st_mtime:
                numpy_copy(load_model(pt)[0]).save(npz)


def network(history_ms, seed):
    """Load a network once per process."""
    key = (history_ms, seed)
    if key not in _nets:
        _nets[key] = NumpyMLP.load(network_path(history_ms, seed))
    return _nets[key]


def make_trajectory(sc, seed, p):
    rng = np.random.default_rng(TEST_SEED0 + seed)
    if sc.pick_and_place:
        return random_pick_and_place(rng, n_points=8)        # 7 moves of 3 s = 21 s
    return random_sinusoid(rng, p)


def payload_at(sc):
    if sc.mp_after is None:
        return None
    return lambda t: sc.mp if t < sc.switch_time else sc.mp_after


def make_controller(method, traj, p, sc, seed):
    if method == "Nominal CTC":
        return CTC(traj, nominal_params())
    if method == "Adaptive":
        return SlotineLi(traj, p, DT)
    if method == "Adaptive + Coulomb":
        return SlotineLi(traj, p, DT, coulomb=True)
    if method == "CTC + NN-a":
        return ResidualCTC(traj, network(0, seed % 3), 0)
    if method == "CTC + NN-h":
        H = int(round(HISTORY_MS / 1000 / HISTORY_STEP))
        return ResidualCTC(traj, network(HISTORY_MS, seed % 3), H)
    if method == "Oracle CTC":
        # the oracle knows the true payload at every instant, also after a switch
        before = CTC(traj, p.with_(mp=sc.mp))
        if sc.mp_after is None:
            return before
        after = CTC(traj, p.with_(mp=sc.mp_after))
        return lambda t, q, dq: before(t, q, dq) if t < sc.switch_time else after(t, q, dq)
    raise ValueError(method)


class Measured:
    """Adds sensor noise to what the controller sees and times each call."""

    def __init__(self, controller, sigma_q, sigma_dq, rng):
        self.controller, self.rng = controller, rng
        self.sigma_q, self.sigma_dq = sigma_q, sigma_dq
        self.seconds, self.calls = 0.0, 0

    def __call__(self, t, q, dq):
        if self.sigma_q or self.sigma_dq:
            q = q + self.sigma_q * self.rng.standard_normal(3)
            dq = dq + self.sigma_dq * self.rng.standard_normal(3)
        t0 = time.perf_counter()
        tau = self.controller(t, q, dq)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return tau


def simulate_case(sc, method, seed):
    """Run one case and return the time series needed for metrics and plots."""
    p = RobotParams()
    plant = p.with_(mp=sc.mp)
    traj = make_trajectory(sc, seed, p)
    ctrl = make_controller(method, traj, p, sc, seed)
    wrapped = Measured(ctrl, sc.sigma_q, sc.sigma_dq, np.random.default_rng(seed))
    q0, dq0, _ = traj(0.0)
    res = simulate(wrapped, plant, q0, dq0, T_FINAL, DT, payload=payload_at(sc))
    err = np.array([traj(t)[0] for t in res.t]) - res.q
    theta = np.array(ctrl.theta_log) if isinstance(ctrl, SlotineLi) else None
    return res, err, wrapped.seconds / wrapped.calls, theta


def switch_response(t, e_norm, switch_time, before=5.0, after=2.0):
    """Peak error after the switch, and how much the error grows: RMS over the 2 s after
    the switch divided by RMS over the 5 s before it. A ratio near 1 means the change
    went almost unnoticed; it needs no threshold, so it compares fairly between methods
    whose baseline errors differ by orders of magnitude."""
    pre = (t >= switch_time - before) & (t < switch_time)
    post = (t >= switch_time) & (t < switch_time + after)
    peak = e_norm[t >= switch_time].max()
    ratio = np.sqrt(np.mean(e_norm[post] ** 2)) / np.sqrt(np.mean(e_norm[pre] ** 2))
    return peak, ratio


def run_case(args):
    """Worker for the process pool: one row of results.csv."""
    sc, method, seed = args
    res, err, sec_per_step, theta = simulate_case(sc, method, seed)
    e_norm = np.rad2deg(np.linalg.norm(err, axis=1))
    ss = res.t >= T_FINAL - STEADY_WINDOW
    row = dict(scenario=sc.id, condition=sc.name, method=method, seed=seed,
               rms_ss_deg=np.sqrt(np.mean(e_norm[ss] ** 2)), max_ss_deg=e_norm[ss].max(),
               rms_all_deg=np.sqrt(np.mean(e_norm**2)), max_all_deg=e_norm.max(),
               effort=np.sum(res.tau**2) * DT, us_per_step=1e6 * sec_per_step,
               mp_hat=np.nan if theta is None else theta[-1, 0],
               peak_deg=np.nan, jump_ratio=np.nan)
    if sc.mp_after is not None:
        row["peak_deg"], row["jump_ratio"] = switch_response(res.t, e_norm, sc.switch_time)
    return row

"""Training data for the residual network.

Each run drives the plant with nominal CTC on a random sinusoid, with a random
payload and a small smooth torque perturbation so the data cover more than the
reference. Signals are stored at 200 Hz (every 5 ms). That grid is also the spacing
of the history window, so the window length can be changed without regenerating.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from ..controllers.ctc import CTC
from ..model.dynamics import dynamics_terms, forward_dynamics
from ..model.params import RobotParams, nominal_params
from ..sim.integrator import simulate
from ..sim.trajectories import random_sinusoid

DT = 1e-3
STORE_EVERY = 5                         # 1 kHz simulation, 200 Hz storage
HISTORY_STEP = DT * STORE_EVERY         # 5 ms between history samples
PERTURB_AMP = np.array([4.0, 8.0, 3.0]) # N m, about 5 % of tau_max


def nominal_torque(q, dq, ddq, nominal):
    M, C, g = dynamics_terms(q, dq, nominal, 0.0)
    return M @ ddq + C @ dq + g


def run_one(seed, t_final=10.0, mp_range=(0.0, 2.5), kappa_c=1.0):
    """Simulate one trajectory and return its signals at 200 Hz."""
    rng = np.random.default_rng(seed)
    p = RobotParams()
    mp = rng.uniform(*mp_range)
    plant = p.with_(mp=mp, kappa_c=kappa_c)
    traj = random_sinusoid(rng, p)
    ctc = CTC(traj, nominal_params())

    # smooth perturbation: two random sines per joint
    w = rng.uniform(0.5, 3.0, size=(3, 2))
    phase = rng.uniform(0.0, 2 * np.pi, size=(3, 2))

    def controller(t, q, dq):
        return ctc(t, q, dq) + PERTURB_AMP * np.sin(w * t + phase).mean(axis=1)

    q0, dq0, _ = traj(0.0)
    res = simulate(controller, plant, q0, dq0, t_final, DT)

    keep = slice(None, None, STORE_EVERY)
    q, dq, tau = res.q[keep], res.dq[keep], res.tau[keep]
    ddq = np.array([forward_dynamics(*x, plant) for x in zip(q, dq, tau)])
    nominal = nominal_params()
    target = tau - np.array([nominal_torque(*x, nominal) for x in zip(q, dq, ddq)])
    return dict(q=q, dq=dq, ddq=ddq, tau=tau, target=target, mp=mp, seed=seed)


def generate(n_traj, first_seed=0, workers=None, **kwargs):
    """Run n_traj simulations, in parallel when workers > 1."""
    seeds = range(first_seed, first_seed + n_traj)
    job = partial(run_one, **kwargs)
    if workers == 1:
        return [job(s) for s in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(job, seeds))


def save(runs, path):
    arrays = {f"{k}_{i}": np.asarray(v, dtype=np.float32) if k in ("q", "dq", "ddq", "tau", "target") else v
              for i, r in enumerate(runs) for k, v in r.items()}
    np.savez_compressed(path, n=len(runs), **arrays)


def load(path):
    data = np.load(path)
    keys = ("q", "dq", "ddq", "tau", "target", "mp", "seed")
    return [{k: data[f"{k}_{i}"].astype(np.float64) for k in keys} for i in range(int(data["n"]))]


def past_residuals(q, dq, tau):
    """Torque the nominal model failed to explain over each 5 ms interval.

    r_j = tau_j - tau_nom(q_j, dq_j, (dq_{j+1} - dq_j) / 5 ms), for j = 0 .. n-2.
    This is a property of the plant, not of the controller, so it means the same
    thing in the training data and in closed loop with the network. Feeding the
    raw past torques instead made the trained network unstable in closed loop,
    because its own output then shows up in its input.
    """
    nominal = nominal_params()
    ddq = np.diff(dq, axis=0) / HISTORY_STEP
    return tau[:-1] - np.array([nominal_torque(a, b, c, nominal)
                                for a, b, c in zip(q[:-1], dq[:-1], ddq)])


def features(q, dq, acc, q_hist, dq_hist, r_hist):
    """Network input: current state and acceleration, then the history window
    (oldest first) of q, dq and the past residual torque."""
    return np.concatenate([q, dq, acc, q_hist.ravel(), dq_hist.ravel(), r_hist.ravel()])


def build_xy(runs, history_ms, every=2):
    """Stack (input, target) pairs from all runs for a given history length.

    every=2 keeps every second sample (100 Hz); neighbouring samples are nearly
    identical, so this halves training time with almost no loss of information.

    Sample k uses q, dq and the residual of the H intervals that ended at or before
    sample k, so the newest residual needs dq at sample k, which is already measured.
    """
    H = int(round(history_ms / 1000 / HISTORY_STEP))
    X, Y = [], []
    for r in runs:
        start = max(H, 1)
        now = np.hstack([r["q"], r["dq"], r["ddq"]])[start:]
        parts = [now]
        if H > 0:
            resid = past_residuals(r["q"], r["dq"], r["tau"])    # resid[j] ends at sample j+1
            signals = {"q": r["q"][:-1], "dq": r["dq"][:-1], "r": resid}
            for name in ("q", "dq", "r"):
                # window starting at j covers intervals j .. j+H-1, the last one ends at j+H
                win = np.lib.stride_tricks.sliding_window_view(signals[name], H, axis=0)
                parts.append(win[start - H:start - H + len(now)].transpose(0, 2, 1)
                             .reshape(len(now), -1))
        X.append(np.hstack(parts)[::every])
        Y.append(r["target"][start:][::every])
    return np.vstack(X).astype(np.float32), np.vstack(Y).astype(np.float32)


def split_runs(runs, rng, fractions=(0.7, 0.15, 0.15)):
    """Split by trajectory so no trajectory appears in two sets."""
    order = rng.permutation(len(runs))
    n_val = max(1, int(fractions[1] * len(runs)))
    n_test = max(1, int(fractions[2] * len(runs)))
    n_train = len(runs) - n_val - n_test
    pick = lambda idx: [runs[i] for i in idx]
    return (pick(order[:n_train]), pick(order[n_train:n_train + n_val]),
            pick(order[n_train + n_val:]))

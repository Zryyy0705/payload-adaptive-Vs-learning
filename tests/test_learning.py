"""Checks of the residual-learning pipeline."""
import numpy as np
import pytest
import torch

from src.controllers.ctc import CTC
from src.controllers.residual import ResidualCTC
from src.learning import data
from src.learning.model import ResidualMLP, numpy_copy
from src.learning.train import train
from src.model.dynamics import friction, payload_terms
from src.model.params import RobotParams, nominal_params
from src.sim.integrator import simulate
from src.sim.trajectories import random_sinusoid

P = RobotParams()


@pytest.fixture(scope="module")
def runs():
    return data.generate(6, workers=1)


def test_feature_rows_match_the_definition(runs):
    r = runs[0]
    H = 10
    X, Y = data.build_xy([r], 50, every=1)
    resid = data.past_residuals(r["q"], r["dq"], r["tau"])
    for k in (H, 37, len(r["q"]) - 1):
        expected = data.features(r["q"][k], r["dq"][k], r["ddq"][k],
                                 r["q"][k - H:k], r["dq"][k - H:k], resid[k - H:k])
        np.testing.assert_allclose(X[k - H], expected, rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(Y[k - H], r["target"][k], rtol=1e-6, atol=1e-5)


def test_past_residual_tracks_the_true_residual(runs):
    # finite-difference estimate over 5 ms versus the exact residual at the start of the interval
    r = runs[1]
    resid = data.past_residuals(r["q"], r["dq"], r["tau"])
    rel = np.linalg.norm(resid - r["target"][:-1]) / np.linalg.norm(r["target"][:-1])
    assert rel < 0.1


def test_split_keeps_trajectories_apart(runs):
    train_r, val_r, test_r = data.split_runs(runs, np.random.default_rng(0))
    seeds = [{int(r["seed"]) for r in part} for part in (train_r, val_r, test_r)]
    assert not (seeds[0] & seeds[1] or seeds[0] & seeds[2] or seeds[1] & seeds[2])
    assert sum(len(s) for s in seeds) == len(runs)


def test_numpy_copy_matches_torch_model():
    torch.manual_seed(0)
    model = ResidualMLP(99)
    X = np.random.default_rng(0).normal(size=(5, 99)).astype(np.float32)
    model.set_normalisation(X, np.random.default_rng(1).normal(size=(5, 3)).astype(np.float32))
    net = numpy_copy(model)
    with torch.no_grad():
        expected = model.predict(torch.from_numpy(X)).numpy()
    for x, y in zip(X, expected):
        np.testing.assert_allclose(net(x.astype(float)), y, rtol=1e-5, atol=1e-5)


def test_training_reduces_error(runs):
    _, summary = train(runs, 50, epochs=3, verbose=False)
    assert np.all(summary["test_rms_Nm"] < summary["test_target_rms_Nm"])


def test_exact_feedforward_correction_tracks_well():
    """With the true residual as 'network' the controller should be close to the oracle."""
    traj = random_sinusoid(np.random.default_rng(5), P)
    plant = P.with_(mp=2.0, kappa_c=0.0)

    def exact(x):
        q, dq, ddq = x[:3], x[3:6], x[6:9]
        Mp, Cp, gp = payload_terms(q, dq, P)
        return plant.mp * (Mp @ ddq + Cp @ dq + gp) + friction(dq, plant)

    q0, dq0, _ = traj(0.0)
    res = simulate(ResidualCTC(traj, exact, 0), plant, q0, dq0, 5.0)
    e = np.array([traj(t)[0] for t in res.t]) - res.q
    assert np.max(np.abs(e)) < np.deg2rad(0.05)


def test_history_wiring_uses_past_residuals():
    """Adding back the latest measured residual should beat nominal CTC: this only works
    if the history window really holds the residuals in the right order."""
    traj = random_sinusoid(np.random.default_rng(6), P)
    plant = P.with_(mp=2.0)
    q0, dq0, _ = traj(0.0)
    latest_residual = lambda x: x[-3:]
    errors = []
    for ctrl in (CTC(traj, nominal_params()), ResidualCTC(traj, latest_residual, 4)):
        res = simulate(ctrl, plant, q0, dq0, 5.0)
        e = np.array([traj(t)[0] for t in res.t]) - res.q
        errors.append(np.sqrt(np.mean(e[-2000:] ** 2)))
    assert errors[1] < 0.5 * errors[0]

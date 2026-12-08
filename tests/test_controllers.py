"""Checks of the trajectories and the classical controllers."""
import numpy as np

from src.controllers.adaptive import SlotineLi
from src.controllers.ctc import CTC
from src.model.params import RobotParams, nominal_params
from src.sim.integrator import simulate
from src.sim.trajectories import random_pick_and_place, random_sinusoid

P = RobotParams()
DT = 1e-3


def derivative(f, t, h=1e-5):
    return (f(t + h) - f(t - h)) / (2 * h)


def run(controller, plant, traj, t_final):
    q0, dq0, _ = traj(0.0)
    res = simulate(controller, plant, q0, dq0, t_final, DT)
    error = np.array([traj(t)[0] for t in res.t]) - res.q
    return res, error


def rms(x):
    return np.sqrt(np.mean(x**2))


def test_sinusoid_derivatives_and_joint_limits():
    for seed in range(5):
        traj = random_sinusoid(np.random.default_rng(seed), P)
        for t in np.linspace(0, 20, 50):
            q, dq, ddq = traj(t)
            np.testing.assert_allclose(dq, derivative(lambda x: traj(x)[0], t), atol=1e-6)
            np.testing.assert_allclose(ddq, derivative(lambda x: traj(x)[1], t), atol=1e-5)
            assert np.all(q >= P.q_min) and np.all(q <= P.q_max)


def test_quintic_reaches_and_holds_each_point():
    traj = random_pick_and_place(np.random.default_rng(0))
    period = traj.move_time + traj.dwell_time
    for k in range(1, len(traj.points)):
        mid_dwell = (k - 1) * period + traj.move_time + 0.5 * traj.dwell_time
        q, dq, ddq = traj(mid_dwell)
        np.testing.assert_allclose(q, traj.points[k], atol=1e-12)
        np.testing.assert_allclose(dq, 0.0, atol=1e-12)
        np.testing.assert_allclose(ddq, 0.0, atol=1e-12)
    for t in np.linspace(0.1, traj.duration - 0.1, 40):
        np.testing.assert_allclose(traj(t)[1], derivative(lambda x: traj(x)[0], t), atol=1e-5)


def test_ctc_with_exact_model_has_no_tracking_error():
    traj = random_sinusoid(np.random.default_rng(1), P)
    plant = P.with_(mp=2.0, kappa_c=0.0)
    _, e = run(CTC(traj, plant), plant, traj, 5.0)
    assert np.max(np.abs(e)) < 1e-4


def test_nominal_ctc_gets_worse_with_heavier_payload():
    traj = random_sinusoid(np.random.default_rng(1), P)
    errors = []
    for mp in (0.0, 2.0, 4.0):
        plant = P.with_(mp=mp, B=np.zeros(3), kappa_c=0.0)
        errors.append(rms(run(CTC(traj, nominal_params()), plant, traj, 5.0)[1]))
    assert errors[0] < 1e-4 < errors[1] < errors[2]


def test_adaptive_learns_payload_and_beats_nominal_ctc():
    traj = random_sinusoid(np.random.default_rng(1), P)
    plant = P.with_(mp=2.0, kappa_c=0.0)
    ctrl = SlotineLi(traj, P, DT)
    _, e_adaptive = run(ctrl, plant, traj, 15.0)
    _, e_nominal = run(CTC(traj, nominal_params()), plant, traj, 15.0)
    last_5s = slice(-5000, None)
    assert rms(e_adaptive[last_5s]) < 0.1 * rms(e_nominal[last_5s])
    assert abs(ctrl.theta[0] - 2.0) < 0.1


def test_projection_keeps_estimates_inside_box():
    # large gains plus unmodelled Coulomb friction would push the estimates out
    traj = random_sinusoid(np.random.default_rng(2), P)
    ctrl = SlotineLi(traj, P, DT, Gamma=[50.0, 500.0, 500.0, 500.0])
    run(ctrl, P.with_(mp=4.0), traj, 5.0)
    log = np.array(ctrl.theta_log)
    assert np.all(log >= ctrl.theta_min) and np.all(log <= ctrl.theta_max)


def test_coulomb_term_removes_friction_error():
    # with Coulomb friction on, plain adaptive control is held back by the unmodelled
    # friction; estimating Fc as well should bring the error down by a large factor
    traj = random_sinusoid(np.random.default_rng(1), P)
    plant = P.with_(mp=2.0)
    errors = []
    for coulomb in (False, True):
        ctrl = SlotineLi(traj, P, DT, coulomb=coulomb)
        errors.append(rms(run(ctrl, plant, traj, 10.0)[1][-3000:]))
        if coulomb:
            assert abs(ctrl.theta[0] - 2.0) < 0.2
            assert np.all(np.abs(ctrl.theta[4:] - P.Fc) < 0.3 * P.Fc)
    assert errors[1] < 0.1 * errors[0]


def test_switch_response_peak_and_ratio():
    from experiments.scenarios import switch_response
    t = np.arange(0, 20, 0.001)
    e = np.where(t < 10, 0.1, 0.3)      # error triples after the switch
    peak, ratio = switch_response(t, e, 10.0)
    assert abs(peak - 0.3) < 1e-12
    assert abs(ratio - 3.0) < 1e-9

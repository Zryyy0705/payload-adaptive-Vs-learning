"""Checks of the dynamic model derived in handwritten/Penurunan_Model_Dinamika.pdf.

Most checks compare the closed-form model with something computed independently:
Jacobians and potential energy from the DH frames, differentiated numerically.
"""
import numpy as np
import pytest

from src.model.dynamics import (coriolis, dynamics_terms, energy, forward_dynamics,
                                friction, gravity, inverse_dynamics, mass_matrix,
                                payload_terms, regressor, regressor_ref)
from src.model.kinematics import com_positions, ee_position, frames
from src.model.params import RobotParams, nominal_params
from src.sim.integrator import simulate

P = RobotParams()
H = 1e-6


N_SAMPLES = 25


def random_state(k):
    """Random q, dq, ddq and payload; sample k is the same on every run."""
    rng = np.random.default_rng(k)
    return (rng.uniform(-np.pi, np.pi, 3), rng.uniform(-2, 2, 3),
            rng.uniform(-5, 5, 3), rng.uniform(0, 4))


def numeric_jacobian(f, q):
    return np.column_stack([(f(q + e) - f(q - e)) / (2 * H) for e in np.eye(3) * H])


def mass_matrix_from_jacobians(q, p):
    T1, T2, T3 = frames(q, p)
    z0, z1 = np.array([0.0, 0.0, 1.0]), T1[:3, 2]
    Jv2 = numeric_jacobian(lambda x: com_positions(x, p)[0], q)
    Jv3 = numeric_jacobian(lambda x: com_positions(x, p)[1], q)
    Jve = numeric_jacobian(lambda x: ee_position(x, p), q)
    Jw2 = np.column_stack([z0, z1, np.zeros(3)])
    Jw3 = np.column_stack([z0, z1, z1])
    R2, R3 = T2[:3, :3], T3[:3, :3]
    M = (p.m2 * Jv2.T @ Jv2 + p.m3 * Jv3.T @ Jv3 + p.mp * Jve.T @ Jve
         + Jw2.T @ R2 @ np.diag(p.I2) @ R2.T @ Jw2
         + Jw3.T @ R3 @ np.diag(p.I3) @ R3.T @ Jw3)
    M[0, 0] += p.I1
    return M + np.diag(p.Jr)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_mass_matrix_matches_jacobians(k):
    q, _, _, mp = random_state(k)
    p = P.with_(mp=mp)
    np.testing.assert_allclose(mass_matrix(q, p), mass_matrix_from_jacobians(q, p), atol=1e-6)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_gravity_is_gradient_of_potential_energy(k):
    q, _, _, mp = random_state(k)
    p = P.with_(mp=mp)

    def potential(x):
        pc2, pc3 = com_positions(x, p)
        return p.g * (p.m2 * pc2[2] + p.m3 * pc3[2] + p.mp * ee_position(x, p)[2])

    grad = np.array([(potential(q + e) - potential(q - e)) / (2 * H) for e in np.eye(3) * H])
    np.testing.assert_allclose(gravity(q, p), grad, atol=1e-6)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_coriolis_matches_christoffel_symbols(k):
    q, dq, _, mp = random_state(k)
    p = P.with_(mp=mp)
    dM = [(mass_matrix(q + e, p) - mass_matrix(q - e, p)) / (2 * H) for e in np.eye(3) * H]
    expected = np.zeros(3)
    for row in range(3):
        for i in range(3):
            for j in range(3):
                c_ij_row = 0.5 * (dM[i][row, j] + dM[j][row, i] - dM[row][i, j])
                expected[row] += c_ij_row * dq[i] * dq[j]
    np.testing.assert_allclose(coriolis(q, dq, p) @ dq, expected, atol=1e-6)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_mdot_minus_2c_is_skew_symmetric(k):
    q, dq, _, mp = random_state(k)
    p = P.with_(mp=mp)
    M_dot = (mass_matrix(q + H * dq, p) - mass_matrix(q - H * dq, p)) / (2 * H)
    N = M_dot - 2 * coriolis(q, dq, p)
    np.testing.assert_allclose(N + N.T, 0.0, atol=1e-6)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_model_is_affine_in_payload(k):
    q, dq, _, mp = random_state(k)
    p = P.with_(mp=mp)
    M0, C0, g0 = dynamics_terms(q, dq, p, 0.0)
    Mp, Cp, gp = payload_terms(q, dq, p)
    M, C, g = dynamics_terms(q, dq, p, mp)
    np.testing.assert_allclose(M, M0 + mp * Mp, atol=1e-12)
    np.testing.assert_allclose(C, C0 + mp * Cp, atol=1e-12)
    np.testing.assert_allclose(g, g0 + mp * gp, atol=1e-12)
    Jve = numeric_jacobian(lambda x: ee_position(x, p), q)
    np.testing.assert_allclose(Mp, Jve.T @ Jve, atol=1e-6)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_regressor_gives_unknown_part_of_dynamics(k):
    q, dq, ddq, mp = random_state(k)
    B = np.random.default_rng(100 + k).uniform(0, 10, 3)
    true = P.with_(mp=mp, B=B, kappa_c=0.0)
    expected = inverse_dynamics(q, dq, ddq, true) - inverse_dynamics(q, dq, ddq, nominal_params())
    np.testing.assert_allclose(regressor(q, dq, ddq, P) @ np.r_[mp, B], expected, atol=1e-9)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_reference_regressor_for_slotine_li(k):
    # C is evaluated at the measured dq but multiplies the reference velocity dq_r
    q, dq, ddq_r, mp = random_state(k)
    rng = np.random.default_rng(200 + k)
    dq_r, B = rng.uniform(-2, 2, 3), rng.uniform(0, 10, 3)
    true = P.with_(mp=mp, B=B, kappa_c=0.0)
    M, C, g = dynamics_terms(q, dq, true, mp)
    M0, C0, g0 = dynamics_terms(q, dq, true, 0.0)
    expected = (M - M0) @ ddq_r + (C - C0) @ dq_r + (g - g0) + B * dq_r
    np.testing.assert_allclose(regressor_ref(q, dq, dq_r, ddq_r, P) @ np.r_[mp, B], expected,
                               atol=1e-9)


def test_mass_matrix_positive_definite_on_grid():
    grid = np.linspace(-np.pi, np.pi, 25)
    for mp in (0.0, 2.5, 4.0):
        p = P.with_(mp=mp)
        for q2 in grid:
            for q3 in grid:
                M = mass_matrix(np.array([0.0, q2, q3]), p)
                np.testing.assert_allclose(M, M.T)
                assert np.linalg.eigvalsh(M)[0] > 0


@pytest.mark.parametrize("mp", [0.0, 2.5])
def test_energy_is_conserved_without_torque_or_friction(mp):
    p = P.with_(mp=mp, B=np.zeros(3), kappa_c=0.0)
    res = simulate(lambda t, q, dq: np.zeros(3), p, [0.3, 0.2, -0.5], [1.0, -0.5, 0.8],
                   t_final=3.0, saturation=False)
    E = np.array([energy(q, dq, p) for q, dq in zip(res.q, res.dq)])
    assert np.max(np.abs(E - E[0])) / abs(E[0]) < 1e-6


def test_friction_only_removes_energy():
    p = P.with_(mp=1.0)
    res = simulate(lambda t, q, dq: np.zeros(3), p, [0.3, 0.2, -0.5], [1.0, -0.5, 0.8],
                   t_final=2.0, saturation=False)
    E = np.array([energy(q, dq, p) for q, dq in zip(res.q, res.dq)])
    assert np.all(np.diff(E) <= 1e-9)


def test_locked_base_reduces_to_planar_two_link_arm():
    # Spong sec. 6.4, with forearm and payload lumped into one body
    p = P.with_(mp=1.5)
    q, dq = np.array([0.7, 0.4, -0.9]), np.array([0.0, 0.6, -1.1])
    M, C, _ = dynamics_terms(q, dq, p, p.mp)
    a2, lc2 = p.a2, p.lc2
    m3 = p.m3 + p.mp
    l3 = (p.m3 * p.lc3 + p.mp * p.a3) / m3
    I3 = p.I3[2] + p.m3 * p.lc3**2 + p.mp * p.a3**2 - m3 * l3**2
    c3, s3 = np.cos(q[2]), np.sin(q[2])
    d11 = p.m2 * lc2**2 + m3 * (a2**2 + l3**2 + 2 * a2 * l3 * c3) + p.I2[2] + I3 + p.Jr[1]
    d12 = m3 * (l3**2 + a2 * l3 * c3) + I3
    d22 = m3 * l3**2 + I3 + p.Jr[2]
    np.testing.assert_allclose(M[1:, 1:], [[d11, d12], [d12, d22]], atol=1e-12)
    h = -m3 * a2 * l3 * s3
    expected = [h * dq[2] * dq[1] + h * (dq[1] + dq[2]) * dq[2], -h * dq[1] ** 2]
    np.testing.assert_allclose((C @ dq)[1:], expected, atol=1e-12)


@pytest.mark.parametrize("mp, g2, g3", [(0.0, 35.2360, 3.2962),
                                         (2.5, 56.4157, 13.8861),
                                         (4.0, 69.1236, 20.2400)])
def test_static_gravity_with_arm_horizontal(mp, g2, g3):
    # straight horizontal arm: torque = sum of m g times horizontal lever arm
    p = P.with_(mp=mp)
    expected2 = p.g * (p.m2 * p.lc2 + p.m3 * (p.a2 + p.lc3) + mp * (p.a2 + p.a3))
    expected3 = p.g * (p.m3 * p.lc3 + mp * p.a3)
    np.testing.assert_allclose(gravity(np.zeros(3), p), [0.0, expected2, expected3], atol=1e-12)
    np.testing.assert_allclose(gravity(np.zeros(3), p)[1:], [g2, g3], atol=1e-3)


def test_no_gravity_torque_with_arm_vertical():
    np.testing.assert_allclose(gravity(np.array([0.0, np.pi / 2, 0.0]), P.with_(mp=4.0)), 0.0,
                               atol=1e-12)


@pytest.mark.parametrize("k", range(10))
def test_forward_and_inverse_dynamics_agree(k):
    q, dq, ddq, mp = random_state(k)
    p = P.with_(mp=mp)
    tau = inverse_dynamics(q, dq, ddq, p)
    np.testing.assert_allclose(forward_dynamics(q, dq, tau, p), ddq, atol=1e-9)


def test_friction_formula():
    p = P.with_(kappa_c=0.5)
    dq = np.array([1.0, -1.0, 0.0])
    np.testing.assert_allclose(friction(dq, p), p.B * dq + 0.5 * p.Fc * np.tanh(dq / p.eps))

"""Model verification (docs/model_derivation.pdf, Sec. 14).

The closed-form model in src/model/dynamics.py is checked against quantities
computed independently from the DH kinematics with finite differences.
"""
import numpy as np
import pytest

from src.model.dynamics import (_terms, coriolis, energy, forward_dynamics, friction, gravity,
                                inverse_dynamics, mass_matrix, payload_terms, regressor,
                                regressor_ref)
from src.model.kinematics import com_positions, ee_position, frames
from src.model.params import RobotParams, nominal_params
from src.sim.integrator import simulate

RNG = np.random.default_rng(0)
P = RobotParams()
N_SAMPLES = 25


def random_state(rng=RNG):
    q = rng.uniform(-np.pi, np.pi, 3)
    dq = rng.uniform(-2, 2, 3)
    ddq = rng.uniform(-5, 5, 3)
    mp = rng.uniform(0, 4)
    return q, dq, ddq, mp


def num_jac(f, q, h=1e-6):
    cols = []
    for i in range(3):
        e = np.zeros(3); e[i] = h
        cols.append((f(q + e) - f(q - e)) / (2 * h))
    return np.column_stack(cols)


def mass_matrix_from_kinematics(q, p):
    """M = sum m J_v^T J_v + J_w^T R I R^T J_w + m_p J_ve^T J_ve + I1 e1 e1^T + Jr."""
    T1, T2, T3 = frames(q, p)
    z0, z1 = np.array([0.0, 0, 1]), T1[:3, 2]
    Jv2 = num_jac(lambda x: com_positions(x, p)[0], q)
    Jv3 = num_jac(lambda x: com_positions(x, p)[1], q)
    Jve = num_jac(lambda x: ee_position(x, p), q)
    Jw2 = np.column_stack([z0, z1, np.zeros(3)])
    Jw3 = np.column_stack([z0, z1, z1])
    R2, R3 = T2[:3, :3], T3[:3, :3]
    M = (p.m2 * Jv2.T @ Jv2 + p.m3 * Jv3.T @ Jv3 + p.mp * Jve.T @ Jve
         + Jw2.T @ R2 @ np.diag(p.I2) @ R2.T @ Jw2
         + Jw3.T @ R3 @ np.diag(p.I3) @ R3.T @ Jw3)
    M[0, 0] += p.I1
    return M + np.diag(p.Jr)


# ------------------------------------------------------------------ V1: M, C, g
@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_mass_matrix_matches_kinematics(k):
    q, _, _, mp = random_state()
    p = P.with_(mp=mp)
    np.testing.assert_allclose(mass_matrix(q, p), mass_matrix_from_kinematics(q, p),
                               atol=1e-6)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_gravity_is_gradient_of_potential(k):
    q, _, _, mp = random_state()
    p = P.with_(mp=mp)

    def potential(x):
        pc2, pc3 = com_positions(x, p)
        pe = ee_position(x, p)
        return p.g * (p.m2 * pc2[2] + p.m3 * pc3[2] + p.mp * pe[2])

    grad = np.array([(potential(q + h) - potential(q - h)) / 2e-6
                     for h in np.eye(3) * 1e-6])
    np.testing.assert_allclose(gravity(q, p), grad, atol=1e-6)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_coriolis_matches_christoffel_of_M(k):
    """C(q,dq) dq = sum_ij c_ijk dq_i dq_j with c_ijk from finite differences of M."""
    q, dq, _, mp = random_state()
    p = P.with_(mp=mp)
    dM = np.stack([(mass_matrix(q + e, p) - mass_matrix(q - e, p)) / 2e-6
                   for e in np.eye(3) * 1e-6])          # dM[i] = dM/dq_i
    cdq = np.zeros(3)
    for kk in range(3):
        for i in range(3):
            for j in range(3):
                c_ijk = 0.5 * (dM[i][kk, j] + dM[j][kk, i] - dM[kk][i, j])
                cdq[kk] += c_ijk * dq[i] * dq[j]
    np.testing.assert_allclose(coriolis(q, dq, p) @ dq, cdq, atol=1e-6)


# ------------------------------------------------------------------ V2: skew symmetry
@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_Mdot_minus_2C_is_skew(k):
    q, dq, _, mp = random_state()
    p = P.with_(mp=mp)
    h = 1e-6
    Mdot = (mass_matrix(q + h * dq, p) - mass_matrix(q - h * dq, p)) / (2 * h)
    N = Mdot - 2 * coriolis(q, dq, p)
    np.testing.assert_allclose(N + N.T, 0, atol=1e-6)


# ------------------------------------------------------------------ V3: payload decomposition
@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_payload_decomposition(k):
    q, dq, _, mp = random_state()
    p = P.with_(mp=mp)
    M0, C0, g0 = _terms(q, dq, p, 0.0)
    Mp, Cp, gp = payload_terms(q, dq, p)
    M, C, g = _terms(q, dq, p, mp)
    np.testing.assert_allclose(M, M0 + mp * Mp, atol=1e-12)
    np.testing.assert_allclose(C, C0 + mp * Cp, atol=1e-12)
    np.testing.assert_allclose(g, g0 + mp * gp, atol=1e-12)
    Jve = num_jac(lambda x: ee_position(x, p), q)
    np.testing.assert_allclose(Mp, Jve.T @ Jve, atol=1e-6)


# ------------------------------------------------------------------ V4: regressor
@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_regressor_linear_parametrisation(k):
    q, dq, ddq, mp = random_state()
    B = RNG.uniform(0, 10, 3)
    p_true = P.with_(mp=mp, B=B, kappa_c=0.0)
    p_nom = nominal_params(P)
    theta = np.r_[mp, B]
    lhs = inverse_dynamics(q, dq, ddq, p_true) - inverse_dynamics(q, dq, ddq, p_nom)
    np.testing.assert_allclose(regressor(q, dq, ddq, P) @ theta, lhs, atol=1e-9)


@pytest.mark.parametrize("k", range(N_SAMPLES))
def test_reference_regressor(k):
    q, dq, ddq_r, mp = random_state()
    dq_r = RNG.uniform(-2, 2, 3)
    B = RNG.uniform(0, 10, 3)
    p_true = P.with_(mp=mp, B=B, kappa_c=0.0)
    p_nom = nominal_params(P)
    M, C, g = _terms(q, dq, p_true, mp)
    M0, C0, g0 = _terms(q, dq, p_nom, 0.0)
    lhs = (M - M0) @ ddq_r + (C - C0) @ dq_r + (g - g0) + B * dq_r
    theta = np.r_[mp, B]
    np.testing.assert_allclose(regressor_ref(q, dq, dq_r, ddq_r, P) @ theta, lhs, atol=1e-9)


# ------------------------------------------------------------------ V5: positive definiteness
def test_mass_matrix_positive_definite_on_grid():
    grid = np.linspace(-np.pi, np.pi, 25)
    lam_min, lam_max = np.inf, 0.0
    for mp in (0.0, 2.5, 4.0):
        p = P.with_(mp=mp)
        for q2 in grid:
            for q3 in grid:
                M = mass_matrix(np.array([0.0, q2, q3]), p)
                np.testing.assert_allclose(M, M.T)
                ev = np.linalg.eigvalsh(M)
                lam_min, lam_max = min(lam_min, ev[0]), max(lam_max, ev[-1])
    assert lam_min > 0
    print(f"lambda_min = {lam_min:.4f}, lambda_max = {lam_max:.4f}")


# ------------------------------------------------------------------ V6: energy conservation
@pytest.mark.parametrize("mp", [0.0, 2.5])
def test_energy_conserved_without_torque_and_friction(mp):
    p = P.with_(mp=mp, B=np.zeros(3), kappa_c=0.0)
    q0, dq0 = np.array([0.3, 0.2, -0.5]), np.array([1.0, -0.5, 0.8])
    res = simulate(lambda t, q, dq: np.zeros(3), p, q0, dq0, t_final=3.0, dt=1e-3,
                   saturation=False)
    E = np.array([energy(q, dq, p) for q, dq in zip(res.q, res.dq)])
    drift = np.max(np.abs(E - E[0])) / max(abs(E[0]), 1.0)
    assert drift < 1e-6, f"relative energy drift {drift:.2e}"


def test_friction_dissipates_energy():
    p = P.with_(mp=1.0)
    q0, dq0 = np.array([0.3, 0.2, -0.5]), np.array([1.0, -0.5, 0.8])
    res = simulate(lambda t, q, dq: np.zeros(3), p, q0, dq0, t_final=2.0, saturation=False)
    E = np.array([energy(q, dq, p) for q, dq in zip(res.q, res.dq)])
    assert np.all(np.diff(E) <= 1e-9)


# ------------------------------------------------------------------ V7: planar reduction
def test_planar_two_link_reduction():
    """With q1 locked, joints 2-3 follow the standard planar 2-link vertical-arm model."""
    p = P.with_(mp=1.5)
    q = np.array([0.7, 0.4, -0.9]); dq = np.array([0.0, 0.6, -1.1])
    M, C, g = _terms(q, dq, p, p.mp)
    a2, a3, lc2, lc3 = p.a2, p.a3, p.lc2, p.lc3
    # planar 2-link with lumped forearm+payload (Spong Sec. 6.4)
    m3e = p.m3 + p.mp
    l3e = (p.m3 * lc3 + p.mp * a3) / m3e
    I3e = p.I3[2] + p.m3 * lc3**2 + p.mp * a3**2 - m3e * l3e**2
    c3, s3 = np.cos(q[2]), np.sin(q[2])
    d11 = (p.m2 * lc2**2 + m3e * (a2**2 + l3e**2 + 2 * a2 * l3e * c3) + p.I2[2] + I3e
           + p.Jr[1])
    d12 = m3e * (l3e**2 + a2 * l3e * c3) + I3e
    d22 = m3e * l3e**2 + I3e + p.Jr[2]
    np.testing.assert_allclose(M[1:, 1:], [[d11, d12], [d12, d22]], atol=1e-12)
    h = -m3e * a2 * l3e * s3
    cdq = np.array([h * dq[2] * dq[1] + h * (dq[1] + dq[2]) * dq[2], -h * dq[1] ** 2])
    np.testing.assert_allclose((C @ dq)[1:], cdq, atol=1e-12)


# ------------------------------------------------------------------ V8: static gravity
@pytest.mark.parametrize("mp, g2, g3", [(0.0, 35.2360, 3.2962),
                                         (2.5, 56.4157, 13.8861),
                                         (4.0, 69.1236, 20.2400)])
def test_static_gravity_horizontal_arm(mp, g2, g3):
    """Arm straight and horizontal: torque = sum of mass * g * horizontal lever arm."""
    p = P.with_(mp=mp)
    gv = gravity(np.zeros(3), p)
    exp2 = p.g * (p.m2 * p.lc2 + p.m3 * (p.a2 + p.lc3) + mp * (p.a2 + p.a3))
    exp3 = p.g * (p.m3 * p.lc3 + mp * p.a3)
    np.testing.assert_allclose(gv, [0.0, exp2, exp3], atol=1e-12)
    np.testing.assert_allclose(gv[1:], [g2, g3], atol=1e-3)


def test_gravity_zero_for_vertical_arm():
    gv = gravity(np.array([0.0, np.pi / 2, 0.0]), P.with_(mp=4.0))
    np.testing.assert_allclose(gv, 0.0, atol=1e-12)


# ------------------------------------------------------------------ consistency
@pytest.mark.parametrize("k", range(10))
def test_forward_inverse_dynamics_consistent(k):
    q, dq, ddq, mp = random_state()
    p = P.with_(mp=mp)
    tau = inverse_dynamics(q, dq, ddq, p)
    np.testing.assert_allclose(forward_dynamics(q, dq, tau, p), ddq, atol=1e-9)


def test_friction_model():
    p = P.with_(kappa_c=0.5)
    dq = np.array([1.0, -1.0, 0.0])
    np.testing.assert_allclose(friction(dq, p),
                               p.B * dq + 0.5 * p.Fc * np.tanh(dq / p.eps))

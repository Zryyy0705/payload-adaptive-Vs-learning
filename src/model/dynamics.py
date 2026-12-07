"""Dynamics of the elbow RRR manipulator.

    M(q) ddq + C(q, dq) dq + g(q) + tau_f(dq) = tau

All closed-form expressions follow docs/model_derivation.pdf:
M (Sec. 6), g (Sec. 7), C via Christoffel symbols (Sec. 8), friction (Sec. 9),
regressor Y (Sec. 12).
"""
import numpy as np

from .params import RobotParams


def _trig(q):
    _, q2, q3 = q
    q23 = q2 + q3
    return np.cos(q2), np.sin(q2), np.cos(q3), np.sin(q3), np.cos(q23), np.sin(q23)


def _terms(q, dq, p: RobotParams, mp: float, links: bool = True, rotor: bool = True):
    """Return (M, C, g). links=False keeps only the payload part (used for M_p, C_p, g_p)."""
    c2, s2, c3, s3, c23, s23 = _trig(q)
    a2, a3, lc2, lc3 = p.a2, p.a3, p.lc2, p.lc3
    m2, m3 = (p.m2, p.m3) if links else (0.0, 0.0)
    I1 = p.I1 if links else 0.0
    I2 = p.I2 if links else np.zeros(3)
    I3 = p.I3 if links else np.zeros(3)
    Jr = p.Jr if rotor else np.zeros(3)

    rho3, h3 = a2 * c2 + lc3 * c23, a2 * s2 + lc3 * s23     # CoM 3: radius, height
    rhoe, he = a2 * c2 + a3 * c23, a2 * s2 + a3 * s23       # end-effector

    # inertia matrix (block diagonal)
    M11 = (I1 + I2[0] * s2**2 + I2[1] * c2**2 + I3[0] * s23**2 + I3[1] * c23**2
           + m2 * (lc2 * c2) ** 2 + m3 * rho3**2 + mp * rhoe**2 + Jr[0])
    M22 = (I2[2] + I3[2] + m2 * lc2**2 + m3 * (a2**2 + lc3**2 + 2 * a2 * lc3 * c3)
           + mp * (a2**2 + a3**2 + 2 * a2 * a3 * c3) + Jr[1])
    M23 = I3[2] + m3 * (lc3**2 + a2 * lc3 * c3) + mp * (a3**2 + a2 * a3 * c3)
    M33 = I3[2] + m3 * lc3**2 + mp * a3**2 + Jr[2]
    M = np.array([[M11, 0.0, 0.0], [0.0, M22, M23], [0.0, M23, M33]])

    # Coriolis / centrifugal (Christoffel)
    sin2q2, sin2q23 = np.sin(2 * q[1]), np.sin(2 * (q[1] + q[2]))
    d2 = ((I2[0] - I2[1]) * sin2q2 + (I3[0] - I3[1]) * sin2q23 - m2 * lc2**2 * sin2q2
          - 2 * m3 * rho3 * h3 - 2 * mp * rhoe * he)
    d3 = (I3[0] - I3[1]) * sin2q23 - 2 * m3 * lc3 * s23 * rho3 - 2 * mp * a3 * s23 * rhoe
    eta = -a2 * (m3 * lc3 + mp * a3) * s3
    dq1, dq2, dq3 = dq
    C = np.array([
        [0.5 * (d2 * dq2 + d3 * dq3), 0.5 * d2 * dq1, 0.5 * d3 * dq1],
        [-0.5 * d2 * dq1, eta * dq3, eta * (dq2 + dq3)],
        [-0.5 * d3 * dq1, -eta * dq2, 0.0],
    ])

    # gravity
    gv = p.g * np.array([0.0,
                         m2 * lc2 * c2 + m3 * rho3 + mp * rhoe,
                         (m3 * lc3 + mp * a3) * c23])
    return M, C, gv


# ---------------------------------------------------------------- full model
def mass_matrix(q, p: RobotParams):
    return _terms(q, np.zeros(3), p, p.mp)[0]


def coriolis(q, dq, p: RobotParams):
    return _terms(q, dq, p, p.mp)[1]


def gravity(q, p: RobotParams):
    return _terms(q, np.zeros(3), p, p.mp)[2]


def friction(dq, p: RobotParams):
    return p.B * dq + p.kappa_c * p.Fc * np.tanh(dq / p.eps)


def inverse_dynamics(q, dq, ddq, p: RobotParams):
    """tau = M ddq + C dq + g + tau_f for parameter set p."""
    M, C, gv = _terms(q, dq, p, p.mp)
    return M @ ddq + C @ dq + gv + friction(dq, p)


def forward_dynamics(q, dq, tau, p: RobotParams):
    """ddq = M^{-1} (tau - C dq - g - tau_f)."""
    M, C, gv = _terms(q, dq, p, p.mp)
    return np.linalg.solve(M, tau - C @ dq - gv - friction(dq, p))


def energy(q, dq, p: RobotParams):
    """Kinetic + potential energy (base height d1 = 0)."""
    _, s2, _, _, _, s23 = _trig(q)
    potential = p.g * (p.m2 * p.lc2 * s2 + p.m3 * (p.a2 * s2 + p.lc3 * s23)
                       + p.mp * (p.a2 * s2 + p.a3 * s23))
    return 0.5 * dq @ mass_matrix(q, p) @ dq + potential


# ---------------------------------------------------------------- payload parts
def payload_terms(q, dq, p: RobotParams):
    """(M_p, C_p, g_p): coefficients of m_p, so that M = M_0 + m_p M_p, etc."""
    return _terms(q, dq, p, 1.0, links=False, rotor=False)


def regressor_ref(q, dq, dq_r, ddq_r, p: RobotParams):
    """Slotine-Li regressor Y(q, dq, dq_r, ddq_r) = [M_p ddq_r + C_p(q,dq) dq_r + g_p | diag(dq_r)].

    Y @ [m_p, B1, B2, B3] is the part of the dynamics the controller does not know.
    """
    Mp, Cp, gp = payload_terms(q, dq, p)
    return np.column_stack([Mp @ ddq_r + Cp @ dq_r + gp, np.diag(dq_r)])


def regressor(q, dq, ddq, p: RobotParams):
    """Y(q, dq, ddq): the special case dq_r = dq, ddq_r = ddq."""
    return regressor_ref(q, dq, dq, ddq, p)

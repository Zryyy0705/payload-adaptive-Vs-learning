"""Rigid-body dynamics of the elbow arm:

    M(q) ddq + C(q, dq) dq + g(q) + tau_f(dq) = tau

The expressions are the closed forms derived in handwritten/Penurunan_Model_Dinamika.pdf
(M from the kinetic energy, g from the potential energy, C from the Christoffel
symbols, and the payload regressor).
"""
import numpy as np


def dynamics_terms(q, dq, p, mp, links=True, rotor=True):
    """Return M, C and g for payload mp.

    With links=False and rotor=False only the payload part is left, so calling it
    with mp=1 gives M_p, C_p, g_p.
    """
    _, q2, q3 = q
    c2, s2, c3, s3 = np.cos(q2), np.sin(q2), np.cos(q3), np.sin(q3)
    c23, s23 = np.cos(q2 + q3), np.sin(q2 + q3)
    a2, a3, lc2, lc3 = p.a2, p.a3, p.lc2, p.lc3

    if links:
        m2, m3, I1, I2, I3 = p.m2, p.m3, p.I1, p.I2, p.I3
    else:
        m2 = m3 = I1 = 0.0
        I2 = I3 = np.zeros(3)
    Jr = p.Jr if rotor else np.zeros(3)

    # horizontal distance from the base axis (rho) and height (h)
    rho3, h3 = a2 * c2 + lc3 * c23, a2 * s2 + lc3 * s23
    rhoe, he = a2 * c2 + a3 * c23, a2 * s2 + a3 * s23

    M11 = (I1 + I2[0] * s2**2 + I2[1] * c2**2 + I3[0] * s23**2 + I3[1] * c23**2
           + m2 * (lc2 * c2) ** 2 + m3 * rho3**2 + mp * rhoe**2 + Jr[0])
    M22 = (I2[2] + I3[2] + m2 * lc2**2 + m3 * (a2**2 + lc3**2 + 2 * a2 * lc3 * c3)
           + mp * (a2**2 + a3**2 + 2 * a2 * a3 * c3) + Jr[1])
    M23 = I3[2] + m3 * (lc3**2 + a2 * lc3 * c3) + mp * (a3**2 + a2 * a3 * c3)
    M33 = I3[2] + m3 * lc3**2 + mp * a3**2 + Jr[2]
    M = np.array([[M11, 0.0, 0.0],
                  [0.0, M22, M23],
                  [0.0, M23, M33]])

    # d2 = dM11/dq2, d3 = dM11/dq3, eta = dM23/dq3
    sin_2q2, sin_2q23 = np.sin(2 * q2), np.sin(2 * (q2 + q3))
    d2 = ((I2[0] - I2[1]) * sin_2q2 + (I3[0] - I3[1]) * sin_2q23 - m2 * lc2**2 * sin_2q2
          - 2 * m3 * rho3 * h3 - 2 * mp * rhoe * he)
    d3 = (I3[0] - I3[1]) * sin_2q23 - 2 * m3 * lc3 * s23 * rho3 - 2 * mp * a3 * s23 * rhoe
    eta = -a2 * (m3 * lc3 + mp * a3) * s3

    dq1, dq2, dq3 = dq
    C = np.array([[0.5 * (d2 * dq2 + d3 * dq3), 0.5 * d2 * dq1, 0.5 * d3 * dq1],
                  [-0.5 * d2 * dq1, eta * dq3, eta * (dq2 + dq3)],
                  [-0.5 * d3 * dq1, -eta * dq2, 0.0]])

    g = p.g * np.array([0.0,
                        m2 * lc2 * c2 + m3 * rho3 + mp * rhoe,
                        (m3 * lc3 + mp * a3) * c23])
    return M, C, g


def mass_matrix(q, p):
    return dynamics_terms(q, np.zeros(3), p, p.mp)[0]


def coriolis(q, dq, p):
    return dynamics_terms(q, dq, p, p.mp)[1]


def gravity(q, p):
    return dynamics_terms(q, np.zeros(3), p, p.mp)[2]


def friction(dq, p):
    return p.B * dq + p.kappa_c * p.Fc * np.tanh(dq / p.eps)


def inverse_dynamics(q, dq, ddq, p):
    M, C, g = dynamics_terms(q, dq, p, p.mp)
    return M @ ddq + C @ dq + g + friction(dq, p)


def forward_dynamics(q, dq, tau, p):
    M, C, g = dynamics_terms(q, dq, p, p.mp)
    return np.linalg.solve(M, tau - C @ dq - g - friction(dq, p))


def energy(q, dq, p):
    """Kinetic plus potential energy, with the base at height zero."""
    s2, s23 = np.sin(q[1]), np.sin(q[1] + q[2])
    potential = p.g * (p.m2 * p.lc2 * s2 + p.m3 * (p.a2 * s2 + p.lc3 * s23)
                       + p.mp * (p.a2 * s2 + p.a3 * s23))
    return 0.5 * dq @ mass_matrix(q, p) @ dq + potential


def payload_terms(q, dq, p):
    """M_p, C_p, g_p such that M = M_0 + m_p M_p (and the same for C and g)."""
    return dynamics_terms(q, dq, p, 1.0, links=False, rotor=False)


def regressor_ref(q, dq, dq_r, ddq_r, p):
    """Slotine-Li regressor, columns ordered as theta = [m_p, B1, B2, B3]."""
    Mp, Cp, gp = payload_terms(q, dq, p)
    return np.column_stack([Mp @ ddq_r + Cp @ dq_r + gp, np.diag(dq_r)])


def regressor(q, dq, ddq, p):
    # the plain regressor is the reference one evaluated on the actual motion
    return regressor_ref(q, dq, dq, ddq, p)

"""Robot parameters: elbow RRR manipulator with PUMA 560 inertial data.

Sources
-------
Armstrong, Khatib & Burdick (1986), ICRA; Corke & Armstrong-Helouvry (1994, 1995);
Robotics Toolbox for Python, model DH.Puma560. Mapping to our simplified elbow
geometry is documented in docs/model_derivation.pdf (Sec. 3).
"""
from dataclasses import dataclass, field, replace

import numpy as np


def _arr(*v):
    return field(default_factory=lambda: np.array(v, dtype=float))


@dataclass
class RobotParams:
    # geometry [m]
    a2: float = 0.4318          # upper arm length
    a3: float = 0.4318          # forearm length (PUMA d4)
    lc2: float = 0.068          # shoulder -> CoM of link 2
    lc3: float = 0.070          # elbow -> CoM of link 3
    d1: float = 0.672           # base height, visualisation only (no effect on dynamics)

    # masses [kg]
    m2: float = 17.4
    m3: float = 4.8

    # inertia about CoM [kg m^2]; x = along link, y = perpendicular in vertical plane,
    # z = joint axis
    I1: float = 0.35
    I2: np.ndarray = _arr(0.13, 0.524, 0.539)
    I3: np.ndarray = _arr(0.0125, 0.066, 0.086)

    # reflected rotor inertia J_m * G^2 [kg m^2]
    Jr: np.ndarray = _arr(200e-6 * 62.6111**2, 200e-6 * 107.815**2, 200e-6 * 53.7063**2)

    # joint-side friction
    B: np.ndarray = _arr(1.48e-3 * 62.6111**2, 0.817e-3 * 107.815**2, 1.38e-3 * 53.7063**2)
    Fc: np.ndarray = _arr(0.5 * (0.395 + 0.435) * 62.6111,
                          0.5 * (0.126 + 0.071) * 107.815,
                          0.5 * (0.132 + 0.105) * 53.7063)
    kappa_c: float = 1.0        # Coulomb scale factor (experiment parameter)
    eps: float = 0.05           # tanh smoothing of sign(dq) [rad/s]

    # payload [kg] (unknown to the controller)
    mp: float = 0.0

    # gravity and actuator limits
    g: float = 9.81
    tau_max: np.ndarray = _arr(80.0, 150.0, 60.0)

    # joint limits [rad] (our convention: q3 = 0 -> forearm straight)
    q_min: np.ndarray = _arr(np.deg2rad(-160), np.deg2rad(-45), np.deg2rad(-135))
    q_max: np.ndarray = _arr(np.deg2rad(160), np.deg2rad(225), np.deg2rad(135))

    def with_(self, **kw) -> "RobotParams":
        """Copy with some fields changed, e.g. p.with_(mp=2.0)."""
        return replace(self, **kw)


def nominal_params(p: RobotParams | None = None) -> RobotParams:
    """Model known to the controller: no payload, no friction."""
    p = p or RobotParams()
    return p.with_(mp=0.0, B=np.zeros(3), kappa_c=0.0)

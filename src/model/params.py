"""Parameters of the elbow arm, taken from the first three joints of the PUMA 560.

Masses, CoM offsets, inertias, rotor inertia, gear ratios and friction come from
Corke's DH.Puma560 model (Robotics Toolbox), which is based on the measurements of
Armstrong, Khatib & Burdick (ICRA 1986). How they map onto our simplified geometry
is worked out in handwritten/Penurunan_Model_Dinamika.pdf.
"""
from dataclasses import dataclass, field, replace

import numpy as np

GEAR = np.array([62.6111, 107.815, 53.7063])        # |G| per joint


def vec(*values):
    return field(default_factory=lambda: np.array(values, dtype=float))


@dataclass
class RobotParams:
    # lengths in m
    a2: float = 0.4318
    a3: float = 0.4318          # PUMA d4, elbow to wrist centre
    lc2: float = 0.068          # shoulder to CoM of link 2
    lc3: float = 0.070          # elbow to CoM of link 3
    d1: float = 0.672           # base height, only used for drawing

    m2: float = 17.4
    m3: float = 4.8

    # inertia about the CoM in kg m^2, axes (along link, normal in the vertical plane, joint axis)
    I1: float = 0.35
    I2: np.ndarray = vec(0.13, 0.524, 0.539)
    I3: np.ndarray = vec(0.0125, 0.066, 0.086)

    # motor-side values moved to the joint side: J G^2, B G^2, |Tc| |G|
    Jr: np.ndarray = vec(*(200e-6 * GEAR**2))
    B: np.ndarray = vec(*(np.array([1.48e-3, 0.817e-3, 1.38e-3]) * GEAR**2))
    Fc: np.ndarray = vec(*(np.array([0.415, 0.0985, 0.1185]) * GEAR))  # mean of the two directions
    kappa_c: float = 1.0        # scales Coulomb friction per experiment
    eps: float = 0.05           # rad/s, width of the tanh used instead of sign()

    mp: float = 0.0             # payload in kg, unknown to the controllers

    g: float = 9.81
    tau_max: np.ndarray = vec(80.0, 150.0, 60.0)
    # joint limits; with our convention q3 = 0 means the forearm is straight
    q_min: np.ndarray = vec(*np.deg2rad([-160.0, -45.0, -135.0]))
    q_max: np.ndarray = vec(*np.deg2rad([160.0, 225.0, 135.0]))

    def with_(self, **changes):
        return replace(self, **changes)


def nominal_params(p=None):
    """What the controllers know: no payload and no friction."""
    p = p or RobotParams()
    return p.with_(mp=0.0, B=np.zeros(3), kappa_c=0.0)

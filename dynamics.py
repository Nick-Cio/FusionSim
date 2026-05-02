"""Relativistic two-body dynamics in 3D with optional Debye screening.

State vector layout (length 12):
    [ x1(3), p1(3), x2(3), p2(3) ]
where p_i is the relativistic 3-momentum p = gamma*m*v.

We integrate x' = v(p) = p / sqrt(m^2 + (p/c)^2) ,
            p' = F(x).
"""
import numpy as np
from constants import c, ke


def velocity_from_momentum(p: np.ndarray, m: float) -> np.ndarray:
    """Relativistic v from p: v = p c^2 / E with E = sqrt((pc)^2 + (mc^2)^2)."""
    p2 = float(np.dot(p, p))
    E = np.sqrt(p2 * c * c + (m * c * c) ** 2)
    return p * (c * c / E)


def kinetic_energy(p: np.ndarray, m: float) -> float:
    p2 = float(np.dot(p, p))
    E = np.sqrt(p2 * c * c + (m * c * c) ** 2)
    return E - m * c * c


def lorentz_gamma(p: np.ndarray, m: float) -> float:
    p2 = float(np.dot(p, p))
    return np.sqrt(1.0 + p2 / (m * c) ** 2)


def coulomb_force(x1, x2, q1, q2, debye_length: float | None = None):
    """Force on particle 1 from particle 2. Optionally screened (Yukawa).

    Pure Coulomb:   F = ke q1 q2 / r^2   (along r_hat)
    Debye-screened: V = ke q1 q2 e^{-r/L} / r
                    F = ke q1 q2 e^{-r/L} (1/r + 1/L) / r * r_hat  (repulsive sign)
    """
    r_vec = x1 - x2
    r = float(np.linalg.norm(r_vec))
    if r == 0.0:
        return np.zeros(3)
    r_hat = r_vec / r
    if debye_length is None or debye_length <= 0:
        F = ke * q1 * q2 / (r * r)
    else:
        s = np.exp(-r / debye_length)
        F = ke * q1 * q2 * s * (1.0 / r + 1.0 / debye_length) / r
    return F * r_hat


def deriv(state: np.ndarray, m1: float, m2: float, q1: float, q2: float,
          debye_length: float | None = None) -> np.ndarray:
    """Right-hand side dy/dt for the relativistic two-body problem."""
    x1 = state[0:3]
    p1 = state[3:6]
    x2 = state[6:9]
    p2 = state[9:12]

    v1 = velocity_from_momentum(p1, m1)
    v2 = velocity_from_momentum(p2, m2)

    F1 = coulomb_force(x1, x2, q1, q2, debye_length)
    F2 = -F1  # Newton's third

    out = np.empty(12)
    out[0:3]  = v1
    out[3:6]  = F1
    out[6:9]  = v2
    out[9:12] = F2
    return out


def total_energy(state, m1, m2, q1, q2):
    """Mechanical total energy: KE1 + KE2 + Coulomb PE (rest energies dropped)."""
    p1 = state[3:6]
    p2 = state[9:12]
    r  = float(np.linalg.norm(state[0:3] - state[6:9]))
    PE = ke * q1 * q2 / r if r > 0 else float("inf")
    return kinetic_energy(p1, m1) + kinetic_energy(p2, m2) + PE


def total_momentum(state):
    return state[3:6] + state[9:12]


def relative_distance(state) -> float:
    return float(np.linalg.norm(state[0:3] - state[6:9]))

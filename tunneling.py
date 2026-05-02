"""Quantum tunneling through the Coulomb barrier (Gamow / WKB).

Barrier penetration probability for s-wave:
    P = exp(-2 * integral from r_n to r_c of kappa(r) dr / hbar)
with kappa(r) = sqrt(2 mu (V(r) - E))  for V(r) > E,
V(r) = ke Z1 Z2 e^2 / r, classical turning point r_c = ke Z1 Z2 e^2 / E.
For E -> 0 this reduces to the analytic Gamow factor

    P_G = exp(-sqrt(E_G / E)),     E_G = 2 mu c^2 (pi alpha Z1 Z2)^2.
"""
import math
from scipy.integrate import quad
from constants import ke, hbar, c, alpha, e
from nuclei import Nuclide, reduced_mass


def coulomb_potential(r: float, Z1: int, Z2: int) -> float:
    return ke * Z1 * Z2 * e * e / r


def gamow_energy(a: Nuclide, b: Nuclide) -> float:
    mu = reduced_mass(a, b)
    return 2.0 * mu * c * c * (math.pi * alpha * a.Z * b.Z) ** 2


def gamow_probability(E_cm: float, a: Nuclide, b: Nuclide) -> float:
    """Pure low-energy Gamow factor exp(-sqrt(E_G / E))."""
    if E_cm <= 0:
        return 0.0
    return math.exp(-math.sqrt(gamow_energy(a, b) / E_cm))


def wkb_tunneling_probability(E_cm: float, a: Nuclide, b: Nuclide,
                              r_inner: float | None = None) -> float:
    """Full WKB penetration through the Coulomb barrier above r_inner.

    E_cm     : center-of-mass kinetic energy (J)
    r_inner  : nuclear contact radius; defaults to R(a)+R(b).
    """
    if E_cm <= 0:
        return 0.0
    if r_inner is None:
        r_inner = a.radius + b.radius

    Z1Z2_e2_k = ke * a.Z * b.Z * e * e
    r_c = Z1Z2_e2_k / E_cm                  # outer turning point
    if r_c <= r_inner:
        return 1.0                          # over-barrier

    mu = reduced_mass(a, b)

    def integrand(r):
        V = Z1Z2_e2_k / r
        if V <= E_cm:
            return 0.0
        return math.sqrt(2.0 * mu * (V - E_cm))

    integral, _ = quad(integrand, r_inner, r_c, limit=200)
    return math.exp(-2.0 * integral / hbar)

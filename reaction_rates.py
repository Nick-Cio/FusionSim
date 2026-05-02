"""Maxwell-Boltzmann averaged reaction rates and Lawson criterion.

For a thermal plasma at temperature T, the reactivity is
    <sigma v> = (8 / (pi mu))^{1/2} * (kT)^{-3/2}
                * integral_0^inf sigma(E) E exp(-E/kT) dE.
The integrand peaks at the Gamow window
    E_0 = ( (kT/2)^2 * E_G )^{1/3}
with width  delta E = (4/sqrt(3)) * sqrt(E_0 * kT).
"""
from __future__ import annotations
import math
import numpy as np
from scipy.integrate import quad

from constants import kB, keV, MeV, e
from nuclei import get, reduced_mass
from cross_sections import cross_section, REACTANTS, Q_value_MeV
from tunneling import gamow_energy


def reactivity(reaction: str, T_K: float) -> float:
    """Maxwell-averaged <sigma v> in m^3/s at temperature T (K)."""
    a, b = REACTANTS[reaction]
    mu = reduced_mass(get(a), get(b))
    kT = kB * T_K
    pref = math.sqrt(8.0 / (math.pi * mu)) / (kT ** 1.5)

    # integrate in keV for numerical scale, then convert
    def integrand_J(E):
        return cross_section(reaction, E) * E * math.exp(-E / kT)

    # most of the contribution comes from the Gamow window; integrate generously
    E_lo, E_hi = 0.1 * keV, 10_000.0 * keV
    val, _ = quad(integrand_J, E_lo, E_hi, limit=400)
    return pref * val


def gamow_peak(reaction: str, T_K: float):
    """Returns (E0, delta_E) of the Gamow window in joules."""
    a, b = REACTANTS[reaction]
    EG = gamow_energy(get(a), get(b))
    kT = kB * T_K
    E0 = ((kT / 2.0) ** 2 * EG) ** (1.0 / 3.0)
    dE = (4.0 / math.sqrt(3.0)) * math.sqrt(E0 * kT)
    return E0, dE


def lawson_triple_product(reaction: str, T_K: float) -> float:
    """Lawson triple product n*tau*T required for ignition (J*s/m^3).

    Q ~ 1 condition for a 50/50 fuel: n tau T >= 12 kT^2 / (<sv> * E_ch),
    where E_ch is the energy carried by charged products (alpha for D-T).
    """
    sv = reactivity(reaction, T_K)
    if sv == 0:
        return float("inf")
    if reaction == "DT":
        E_ch = 3.5 * MeV       # alpha energy
    elif reaction == "DHe3":
        E_ch = Q_value_MeV(reaction) * MeV
    else:
        E_ch = 0.5 * Q_value_MeV(reaction) * MeV
    kT = kB * T_K
    # nT*tau >= 12 kT / (<sv> E_ch); triple product n*tau*T returned in keV*s/m^3 form
    n_tau = 12.0 * kT / (sv * E_ch)
    return n_tau * (kT / keV)   # units: (s/m^3) * keV

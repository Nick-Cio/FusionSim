"""Astrophysical S-factor parametrizations for fusion cross sections.

The fusion cross section is conventionally written

    sigma(E) = S(E) / E * exp(-sqrt(E_G / E))                      (1)

where E is the center-of-mass kinetic energy, E_G is the Gamow energy
(see tunneling.gamow_energy), and S(E) is the smooth astrophysical
S-factor (in units of [energy * area], typically keV*barn).

We use Bosch-Hale (1992) rational fits for the dominant terrestrial
reactions and a constant low-energy S(0) for p-p (which has no
laboratory cross section because of the weak interaction).

Returned cross sections are in m^2.
"""
from __future__ import annotations
import math
from constants import keV, barn
from nuclei import get
from tunneling import gamow_energy

millibarn = 1e-3 * barn


# Bosch-Hale parameters: BG (sqrt(Gamow energy) in keV^{1/2}),
# rational coefficients A1..A5, B1..B4, valid energy range in keV.
# Source: H.-S. Bosch & G.M. Hale, Nucl. Fusion 32, 611 (1992).
_BH = {
    "DT": dict(
        BG=34.3827,
        A=[6.927e4, 7.454e8, 2.050e6, 5.2002e4, 0.0],
        B=[6.38e1, -9.95e-1, 6.981e-5, 1.728e-4],
        Erange=(0.5, 4_700.0),
    ),
    "DDn": dict(  # D + D -> n + He3
        BG=31.3970,
        A=[5.3701e4, 3.3027e2, -1.2706e-1, 2.9327e-5, -2.5151e-9],
        B=[0.0, 0.0, 0.0, 0.0],
        Erange=(0.5, 5_000.0),
    ),
    "DDp": dict(  # D + D -> p + T
        BG=31.3970,
        A=[5.5576e4, 2.1054e2, -3.2638e-2, 1.4987e-6, 1.8181e-10],
        B=[0.0, 0.0, 0.0, 0.0],
        Erange=(0.5, 5_000.0),
    ),
    "DHe3": dict(
        BG=68.7508,
        A=[5.7501e6, 2.5226e3, 4.5566e1, 0.0, 0.0],
        B=[-3.1995e-3, -8.5530e-6, 5.9014e-8, 0.0],
        Erange=(0.3, 900.0),
    ),
}


def _bosch_hale_S(reaction: str, E_keV: float) -> float:
    """Bosch-Hale astrophysical S-factor in keV*millibarn (paper units)."""
    p = _BH[reaction]
    A1, A2, A3, A4, A5 = p["A"]
    B1, B2, B3, B4 = p["B"]
    num = A1 + E_keV * (A2 + E_keV * (A3 + E_keV * (A4 + E_keV * A5)))
    den = 1.0 + E_keV * (B1 + E_keV * (B2 + E_keV * (B3 + E_keV * B4)))
    return num / den


def cross_section(reaction: str, E_cm: float) -> float:
    """Fusion cross section sigma(E) in m^2. E_cm in joules.

    Reactions: 'DT', 'DDn', 'DDp', 'DHe3', 'pp'.
    """
    if E_cm <= 0:
        return 0.0
    if reaction == "pp":
        # p-p is weak-interaction-mediated. S(0) ~ 4e-22 keV*barn (Adelberger 2011).
        # convert to keV*mb so the rest of the function is unit-consistent.
        S_mb = 4.0e-22 * 1e3                      # keV * mb
        E_keV = E_cm / keV
        EG_keV = gamow_energy(get("p"), get("p")) / keV
        sigma_mb = (S_mb / E_keV) * math.exp(-math.sqrt(EG_keV / E_keV))
        return sigma_mb * millibarn

    if reaction not in _BH:
        raise KeyError(reaction)

    E_keV = E_cm / keV
    S = _bosch_hale_S(reaction, E_keV)            # keV*mb
    BG = _BH[reaction]["BG"]                      # keV^{1/2}
    sigma_mb = (S / E_keV) * math.exp(-BG / math.sqrt(E_keV))
    return sigma_mb * millibarn                   # m^2


REACTANTS = {
    "DT":   ("D",  "T"),
    "DDn":  ("D",  "D"),
    "DDp":  ("D",  "D"),
    "DHe3": ("D",  "He3"),
    "pp":   ("p",  "p"),
}


def Q_value_MeV(reaction: str) -> float:
    """Fusion Q-value (released energy) for each channel."""
    return {
        "DT":   17.589,
        "DDn":  3.269,
        "DDp":  4.033,
        "DHe3": 18.353,
        "pp":   1.442,    # net p-p -> D + e+ + nu, neutrinos take some
    }[reaction]

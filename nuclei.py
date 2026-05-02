"""Nuclide registry. Masses are atomic masses minus Z*m_e (nuclear masses)
to high accuracy, in kg."""
from dataclasses import dataclass
from constants import amu, e, r0, me

@dataclass(frozen=True)
class Nuclide:
    symbol: str
    Z: int
    A: int
    mass_amu: float          # atomic mass in u (we strip electrons below)

    @property
    def mass(self) -> float:
        # nuclear (not atomic) rest mass
        return self.mass_amu * amu - self.Z * me

    @property
    def charge(self) -> float:
        return self.Z * e

    @property
    def radius(self) -> float:
        return r0 * self.A ** (1.0 / 3.0)


# atomic-mass-evaluation values (u). Good to ~7 sig figs.
NUCLIDES = {
    "p":   Nuclide("p",    1,  1, 1.007_825_032),
    "D":   Nuclide("D",    1,  2, 2.014_101_778),
    "T":   Nuclide("T",    1,  3, 3.016_049_281),
    "He3": Nuclide("He3",  2,  3, 3.016_029_322),
    "He4": Nuclide("He4",  2,  4, 4.002_603_254),
    "Li6": Nuclide("Li6",  3,  6, 6.015_122_887),
    "Li7": Nuclide("Li7",  3,  7, 7.016_003_437),
    "B11": Nuclide("B11",  5, 11, 11.009_305_166),
    "C12": Nuclide("C12",  6, 12, 12.000_000_000),
}


def get(sym: str) -> Nuclide:
    return NUCLIDES[sym]


def reduced_mass(a: Nuclide, b: Nuclide) -> float:
    return a.mass * b.mass / (a.mass + b.mass)

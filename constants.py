"""Physical constants in SI units."""
import math

c       = 299_792_458.0          # speed of light (m/s)
e       = 1.602_176_634e-19      # elementary charge (C)
eps0    = 8.854_187_8128e-12     # vacuum permittivity (F/m)
ke      = 1.0 / (4.0 * math.pi * eps0)  # Coulomb constant (N m^2 / C^2)
hbar    = 1.054_571_817e-34      # reduced Planck (J s)
h       = 2.0 * math.pi * hbar
kB      = 1.380_649e-23          # Boltzmann (J/K)
amu     = 1.660_539_066_60e-27   # atomic mass unit (kg)
me      = 9.109_383_701_5e-31    # electron mass (kg)
NA      = 6.022_140_76e23
alpha   = e * e * ke / (hbar * c)   # fine-structure constant ~ 1/137
r0      = 1.25e-15               # nuclear radius constant (m); R = r0 * A^(1/3)

# energy unit conversions
eV      = e
keV     = 1e3 * e
MeV     = 1e6 * e
barn    = 1e-28                  # m^2

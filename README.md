# FusionSim

> Personal research project. Committing this older work to GitHub so I can
> share it as part of my **Y Combinator Startup School application**.

A 3D, relativistic two-body fusion simulator built from first principles to
answer a question I kept coming back to: *what does it actually take, at the
nuclear scale, to make two charged particles fuse?* I started with the
simplest possible model — two protons colliding head-on under Coulomb
repulsion — and progressively added the physics needed to make the answer
quantitative: relativistic momentum, higher-order integrators, WKB
tunneling, and finally Bosch–Hale cross sections and Maxwell-averaged
reactivity so the results could be compared directly against experimental
fusion data.

## What this adds beyond the original notebook

| Original                              | Here                                                                 |
|---------------------------------------|----------------------------------------------------------------------|
| 1D head-on collision                  | 3D collisions with arbitrary impact parameter                        |
| Euler + Verlet (relativistic)         | Euler, velocity-Verlet, **classical RK4**, **adaptive Dormand-Prince RK45**, **4th-order Yoshida symplectic** |
| Adaptive `dt` by force change         | PI-controlled adaptive RK45 with `(rtol, atol)` error norm           |
| Plain Coulomb                         | Coulomb + optional **Debye-screened (Yukawa)** interaction           |
| Single proton-proton case             | Nuclide registry: p, D, T, ³He, ⁴He, ⁶Li, ⁷Li, ¹¹B, ¹²C              |
| WKB tunneling for one velocity sweep  | WKB tunneling + Bosch-Hale **astrophysical S-factor** cross sections for D-T, D-D (n and p branches), D-³He, p-p |
| Maxwell-Boltzmann distribution plot   | Maxwell-averaged reactivity ⟨σv⟩(T), **Gamow peak** localization, **Lawson triple product** for ignition |
| Static plots                          | Static plots + 3D collision animation (GIF)                          |

## Layout

```
constants.py        SI physical constants
nuclei.py           Nuclide database (mass, charge, radius)
dynamics.py         Relativistic Hamiltonian RHS, Coulomb / Yukawa force
integrators.py      Euler, Verlet, RK4, adaptive RK45, Yoshida-4 symplectic
tunneling.py        WKB barrier penetration + analytic Gamow factor
cross_sections.py   Bosch-Hale σ(E) for D-T, D-D, D-³He, plus p-p
reaction_rates.py   ⟨σv⟩(T), Gamow peak, Lawson triple product
simulation.py       Run a collision with the chosen integrator
visualize.py        All plotting and animation
main.py             Runs every experiment and writes ./figures/
```

## Run

```bash
cd FusionSim
python3 main.py
```

Requires `numpy`, `scipy`, `matplotlib`. The animation step needs `Pillow`.

Outputs land in `./figures/`:

1. `01_collision_dt.png` — off-axis D–T trajectory and approach distance.
2. `02_energy_drift.png` — relative energy drift for Euler/Verlet/RK4/Yoshida-4.
3. `03_pfusion_<rxn>.png` — WKB tunneling probability vs relative velocity.
4. `04_cross_sections.png` — σ(E) curves for the major reactions.
5. `05_reactivity.png` — ⟨σv⟩(T) for the major reactions.
6. `06_gamow_peak.png` — Gamow window for D–T at fusion-relevant T.
7. `07_lawson.png` — Lawson nτT vs T with the ITER-class target.
8. `08_collision_dt.gif` — 3D animation of the off-axis collision.

## Why RK4 instead of Verlet for the trajectory?

RK4 is fourth-order accurate per step in *all* state variables, which makes
the close-approach dynamics (where forces are huge) much more faithful. It
is *not* symplectic, so over very long integration windows it slowly leaks
energy. The Yoshida-4 symplectic integrator is included to demonstrate the
trade-off: superior long-term energy conservation at the cost of a more
expensive composition step. The integrator-comparison figure makes the
trade-off explicit.

## Physics references

* H.-S. Bosch & G.M. Hale, *Improved formulas for fusion cross-sections*,
  Nucl. Fusion **32**, 611 (1992).
* H. Yoshida, *Construction of higher order symplectic integrators*,
  Phys. Lett. A **150**, 262 (1990).
* J.R. Dormand & P.J. Prince, *A family of embedded Runge-Kutta formulae*,
  J. Comput. Appl. Math. **6**, 19 (1980).
* E.G. Adelberger et al., *Solar fusion cross sections II*,
  Rev. Mod. Phys. **83**, 195 (2011) — used for the p-p S-factor.

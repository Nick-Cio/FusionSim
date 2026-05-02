"""Run the full study and produce all figures.

Experiments performed:
    1. Single off-axis D-T collision integrated with RK4 -> trajectories.
    2. Integrator comparison (Euler / Verlet / RK4 / Yoshida-4) on energy drift.
    3. P(fusion) vs relative velocity for p-p, D-D, D-T using full WKB.
    4. Bosch-Hale cross sections vs energy for D-T, D-D, D-He3.
    5. Maxwell-averaged reactivity <sigma v>(T) for the same reactions.
    6. Gamow peak visualization for D-T at solar core temperature.
    7. Lawson triple product n*tau*T(T) for D-T.
    8. 3D animation of an off-axis collision.
"""
from __future__ import annotations
import math
import numpy as np

from constants import keV, kB, MeV, c
from nuclei import get, reduced_mass
from tunneling import wkb_tunneling_probability
from cross_sections import cross_section, REACTANTS
from reaction_rates import reactivity, gamow_peak, lawson_triple_product
from simulation import initial_state, run
import visualize as viz


def banner(s):
    print("\n" + "=" * 72)
    print(" " + s)
    print("=" * 72)


# ---------------------------------------------------------------------------
# 1. Off-axis D-T collision integrated with RK4
# ---------------------------------------------------------------------------
def experiment_collision():
    banner("1. Off-axis D-T collision (RK4)")
    D, T = get("D"), get("T")
    v_rel = 6.0e6  # m/s, ~ 200 keV CM
    state0 = initial_state(D, T, v_cm_kev=v_rel,
                           impact_b=2e-13, separation=2e-12)
    sim = run(D, T, state0, integrator="rk4",
              dt=2e-22, n_steps=80_000)
    print(f"  closest approach r_min = {sim.r_min:.3e} m")
    print(f"  steps taken            = {len(sim.t)}")
    viz.plot_trajectories(sim, "D-T collision @ v_rel=6e6 m/s, b=0.2 fm",
                          "01_collision_dt.png")
    return sim


# ---------------------------------------------------------------------------
# 2. Integrator energy-drift comparison on a head-on p-p collision
# ---------------------------------------------------------------------------
def experiment_integrators():
    banner("2. Integrator comparison (head-on p-p)")
    p = get("p")
    state0 = initial_state(p, p, v_cm_kev=4.0e6,
                           impact_b=0.0, separation=2e-12)
    sims = {}
    dt = 5e-22
    n  = 60_000
    for name in ("euler", "verlet", "rk4", "yoshida4"):
        sim = run(p, p, state0, integrator=name,
                  dt=dt, n_steps=n, stop_when_receding=False)
        E_max_drift = float(np.max(np.abs(sim.energy - sim.energy[0])
                                    / abs(sim.energy[0])))
        print(f"  {name:9s}  max |dE/E| = {E_max_drift:.3e}")
        sims[name] = sim
    viz.plot_energy_drift(sims, "02_energy_drift.png")
    return sims


# ---------------------------------------------------------------------------
# 3. WKB P(fusion) vs velocity
# ---------------------------------------------------------------------------
def experiment_pfusion():
    banner("3. WKB tunneling probability vs relative velocity")
    pairs = [("pp", "p", "p"),
             ("DD", "D", "D"),
             ("DT", "D", "T")]
    velocities = np.linspace(3e5, 1.5e7, 60)
    for label, A, B in pairs:
        a, b = get(A), get(B)
        mu = reduced_mass(a, b)
        Ps = []
        for v in velocities:
            E_cm = 0.5 * mu * v * v
            Ps.append(wkb_tunneling_probability(E_cm, a, b))
        v_for_half = velocities[np.argmin(np.abs(np.array(Ps) - 0.5))]
        print(f"  {label}: P=0.5 around v_rel = {v_for_half:.3e} m/s "
              f"({0.5*mu*v_for_half**2/keV:.1f} keV CM)")
        viz.plot_pfusion_vs_velocity(velocities, Ps, label,
                                     f"03_pfusion_{label}.png")


# ---------------------------------------------------------------------------
# 4. Cross sections and reactivities
# ---------------------------------------------------------------------------
def experiment_cross_sections():
    banner("4. Bosch-Hale fusion cross sections")
    reactions = ["DT", "DDn", "DDp", "DHe3"]
    energies_keV = np.logspace(0, 3, 200)
    sigmas = {r: np.array([cross_section(r, E * keV) for E in energies_keV])
              for r in reactions}
    for r in reactions:
        peak_idx = int(np.argmax(sigmas[r]))
        print(f"  {r:5s}  peak sigma = {sigmas[r][peak_idx]*1e28:.3f} barn"
              f" at E_cm = {energies_keV[peak_idx]:.1f} keV")
    viz.plot_cross_sections(reactions, energies_keV, sigmas,
                            "04_cross_sections.png")
    return reactions, energies_keV, sigmas


def experiment_reactivity():
    banner("5. Maxwell-averaged reactivity <sigma v>(T)")
    reactions = ["DT", "DDn", "DDp", "DHe3"]
    T_keV = np.logspace(0, 2.3, 30)        # 1 - 200 keV
    T_K   = T_keV * keV / kB
    sv = {r: np.array([reactivity(r, t) for t in T_K]) for r in reactions}
    for r in reactions:
        i10 = int(np.argmin(np.abs(T_keV - 10.0)))
        print(f"  {r:5s}  <sv>(T=10 keV) = {sv[r][i10]:.3e} m^3/s")
    viz.plot_reactivity(reactions, T_keV, sv, "05_reactivity.png")
    return T_keV, sv


# ---------------------------------------------------------------------------
# 6. Gamow peak visualization
# ---------------------------------------------------------------------------
def experiment_gamow_peak():
    banner("6. Gamow peak for D-T at T = 15 keV")
    T_keV = 15.0
    T_K = T_keV * keV / kB
    a, b = get("D"), get("T")
    EG = math.exp  # placeholder
    from cross_sections import cross_section
    E0, dE = gamow_peak("DT", T_K)
    print(f"  E0 = {E0/keV:.2f} keV, ΔE = {dE/keV:.2f} keV")
    E_grid = np.linspace(0.1, 4 * (E0 + dE), 400)
    integrand = np.array([cross_section("DT", E) * E
                          * math.exp(-E / (kB * T_K))
                          for E in E_grid])
    viz.plot_gamow_peak("DT", T_K, E_grid, integrand, E0, dE,
                        "06_gamow_peak.png")


# ---------------------------------------------------------------------------
# 7. Lawson triple product
# ---------------------------------------------------------------------------
def experiment_lawson():
    banner("7. Lawson triple product for D-T")
    T_keV = np.logspace(0.3, 2.0, 30)      # 2 - 100 keV
    triple = []
    for tk in T_keV:
        T_K = tk * keV / kB
        triple.append(lawson_triple_product("DT", T_K))
    triple = np.array(triple)
    i = int(np.argmin(triple))
    print(f"  minimum n*tau*T = {triple[i]:.3e} keV s/m^3"
          f" at T ≈ {T_keV[i]:.1f} keV")

    import matplotlib.pyplot as plt, os
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.loglog(T_keV, triple)
    ax.axhline(3e21, ls="--", color="red",
               label="ITER target ≈ 3e21 keV s/m^3")
    ax.set_xlabel("T (keV)")
    ax.set_ylabel("required n τ T (keV s / m^3)")
    ax.set_title("Lawson triple product for D-T")
    ax.legend()
    ax.grid(True, which="both", lw=0.25)
    fig.savefig(os.path.join(viz.FIGDIR, "07_lawson.png"),
                dpi=140, bbox_inches="tight")


# ---------------------------------------------------------------------------
# 8. 3D animation
# ---------------------------------------------------------------------------
def experiment_animation(sim):
    banner("8. 3D animation of D-T collision")
    try:
        path = viz.animate_3d(sim, "08_collision_dt.gif", every=200)
        print(f"  wrote {path}")
    except Exception as exc:
        print(f"  animation skipped ({exc})")


# ---------------------------------------------------------------------------

def main():
    sim = experiment_collision()
    experiment_integrators()
    experiment_pfusion()
    experiment_cross_sections()
    experiment_reactivity()
    experiment_gamow_peak()
    experiment_lawson()
    experiment_animation(sim)
    print("\nAll figures written to ./figures/\n")


if __name__ == "__main__":
    main()

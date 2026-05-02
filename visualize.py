"""Plotting utilities. All figures are saved into ./figures/."""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

FIGDIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIGDIR, exist_ok=True)


def _save(fig, name):
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trajectories(sim, title, fname):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    Ys = sim.states
    axes[0].plot(sim.t, Ys[:, 0], label="x of nucleus 1")
    axes[0].plot(sim.t, Ys[:, 6], label="x of nucleus 2")
    axes[0].axvline(sim.t[sim.r_min_idx], ls="--", color="grey", lw=0.8)
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel("x position (m)")
    axes[0].set_title(f"{title} — positions")
    axes[0].legend()
    axes[0].grid(True, lw=0.25)

    Ds = np.linalg.norm(Ys[:, 0:3] - Ys[:, 6:9], axis=1)
    axes[1].semilogy(sim.t, Ds)
    axes[1].axhline(sim.r_min, ls="--", color="red",
                    label=f"r_min = {sim.r_min:.3e} m")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("inter-nuclear distance (m)")
    axes[1].set_title("approach")
    axes[1].legend()
    axes[1].grid(True, lw=0.25, which="both")
    return _save(fig, fname)


def plot_energy_drift(sims_by_name, fname):
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, sim in sims_by_name.items():
        E0 = sim.energy[0]
        rel = (sim.energy - E0) / abs(E0)
        ax.plot(sim.t, rel, label=name)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("relative energy drift (E - E0)/|E0|")
    ax.set_title("Integrator comparison: energy conservation")
    ax.legend()
    ax.grid(True, lw=0.25)
    return _save(fig, fname)


def plot_pfusion_vs_velocity(velocities, probabilities, label, fname):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.array(velocities) / 1e6, probabilities, lw=2)
    ax.set_xlabel("relative velocity (10^6 m/s)")
    ax.set_ylabel("WKB tunneling probability")
    ax.set_title(f"P(fusion via tunneling) — {label}")
    ax.grid(True, lw=0.25)
    return _save(fig, fname)


def plot_cross_sections(reactions, energies_keV, sigmas, fname):
    fig, ax = plt.subplots(figsize=(9, 5))
    for r in reactions:
        ax.loglog(energies_keV, sigmas[r] * 1e28, label=r)  # in barns
    ax.set_xlabel("E_cm (keV)")
    ax.set_ylabel("cross section (barn)")
    ax.set_title("Fusion cross sections (Bosch-Hale)")
    ax.legend()
    ax.grid(True, which="both", lw=0.25)
    return _save(fig, fname)


def plot_reactivity(reactions, T_keV, sv, fname):
    fig, ax = plt.subplots(figsize=(9, 5))
    for r in reactions:
        ax.loglog(T_keV, sv[r], label=r)
    ax.set_xlabel("T (keV)")
    ax.set_ylabel("<sigma v>  (m^3 / s)")
    ax.set_title("Maxwell-averaged reactivity")
    ax.grid(True, which="both", lw=0.25)
    ax.legend()
    return _save(fig, fname)


def plot_gamow_peak(reaction, T_K, E_grid, integrand, E0, dE, fname):
    from constants import keV
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(E_grid / keV, integrand / integrand.max())
    ax.axvspan((E0 - dE / 2) / keV, (E0 + dE / 2) / keV,
               alpha=0.2, color="orange", label="Gamow window")
    ax.axvline(E0 / keV, color="red", ls="--", label=f"E0 = {E0/keV:.2f} keV")
    ax.set_xlabel("E_cm (keV)")
    ax.set_ylabel("normalized integrand")
    ax.set_title(f"Gamow peak — {reaction} at T={T_K:.2e} K")
    ax.legend()
    ax.grid(True, lw=0.25)
    return _save(fig, fname)


def animate_3d(sim, fname, every=20):
    Ys = sim.states[::every]
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    span = max(np.ptp(Ys[:, 0]), np.ptp(Ys[:, 6]),
               np.ptp(Ys[:, 1]), np.ptp(Ys[:, 7])) * 0.6 + 1e-15
    cx = 0.5 * (np.mean(Ys[:, 0]) + np.mean(Ys[:, 6]))
    cy = 0.5 * (np.mean(Ys[:, 1]) + np.mean(Ys[:, 7]))
    ax.set_xlim(cx - span, cx + span)
    ax.set_ylim(cy - span, cy + span)
    ax.set_zlim(-span, span)
    ax.set_title("Two-nucleus trajectory")

    p1, = ax.plot([], [], [], "o-", lw=1, ms=6, label="nucleus 1")
    p2, = ax.plot([], [], [], "o-", lw=1, ms=6, label="nucleus 2")
    ax.legend()

    def update(i):
        p1.set_data(Ys[:i, 0], Ys[:i, 1])
        p1.set_3d_properties(Ys[:i, 2])
        p2.set_data(Ys[:i, 6], Ys[:i, 7])
        p2.set_3d_properties(Ys[:i, 8])
        return p1, p2

    anim = FuncAnimation(fig, update, frames=len(Ys),
                         interval=30, blit=False)
    path = os.path.join(FIGDIR, fname)
    anim.save(path, writer=PillowWriter(fps=24))
    plt.close(fig)
    return path

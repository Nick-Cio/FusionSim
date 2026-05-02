"""High-level simulation driver: builds initial state, runs an integrator,
records diagnostics."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

from constants import c
from nuclei import Nuclide, reduced_mass
from dynamics import (deriv, total_energy, total_momentum,
                      relative_distance, kinetic_energy)
from integrators import (step_rk4, step_euler, step_verlet, step_yoshida4,
                         integrate_adaptive, make_drift_kick)


@dataclass
class SimResult:
    t: np.ndarray            # (N,) time
    states: np.ndarray       # (N, 12) state history
    energy: np.ndarray       # (N,) total mechanical energy
    momentum: np.ndarray     # (N, 3) total momentum
    r_min: float             # closest approach (m)
    r_min_idx: int
    integrator: str


def initial_state(a: Nuclide, b: Nuclide, *,
                  v_cm_kev: float, impact_b: float = 0.0,
                  separation: float = 5e-12) -> np.ndarray:
    """Build a head-on or off-axis collision in the CM frame.

    v_cm_kev : kinetic energy of *each* nucleus in the lab-equivalent
               head-on case, expressed by the relative-motion velocity
               magnitude in m/s. (Pass directly as m/s.)
    impact_b : impact parameter (m). 0 = head-on.
    separation : initial inter-nuclear distance along x (m).
    """
    x1 = np.array([-separation / 2, +impact_b / 2, 0.0])
    x2 = np.array([+separation / 2, -impact_b / 2, 0.0])

    mu = reduced_mass(a, b)
    # relative velocity v_rel directed along +x for nucleus 1, -x for 2,
    # split so that total CM momentum is zero.
    v_rel = v_cm_kev
    v1 = +v_rel * b.mass / (a.mass + b.mass)
    v2 = -v_rel * a.mass / (a.mass + b.mass)

    # relativistic momentum p = gamma m v
    def p_of(v, m):
        gamma = 1.0 / np.sqrt(1.0 - (v / c) ** 2)
        return np.array([gamma * m * v, 0.0, 0.0])

    p1 = p_of(v1, a.mass)
    p2 = p_of(v2, b.mass)

    return np.concatenate([x1, p1, x2, p2])


def run(a: Nuclide, b: Nuclide, state0: np.ndarray, *,
        integrator: str = "rk4",
        dt: float = 1e-22,
        n_steps: int = 200_000,
        debye_length: float | None = None,
        stop_when_receding: bool = True,
        rtol: float = 1e-10) -> SimResult:
    """Integrate the two-body problem with the chosen method."""
    m1, m2, q1, q2 = a.mass, b.mass, a.charge, b.charge

    def f(s):
        return deriv(s, m1, m2, q1, q2, debye_length)

    if integrator == "adaptive":
        def stop(s):
            r = relative_distance(s)
            return r > 2.0 * relative_distance(state0)
        # set t_end generously; the predicate will halt early
        t_end = n_steps * dt
        Ts, Ys = integrate_adaptive(state0, t_end, f, rtol=rtol,
                                    dt_init=dt, dt_max=dt * 100.0,
                                    stop_predicate=stop if stop_when_receding else None)
    else:
        Ys = np.empty((n_steps + 1, 12))
        Ts = np.empty(n_steps + 1)
        Ys[0] = state0
        Ts[0] = 0.0
        s = state0.copy()
        r0 = relative_distance(state0)
        last_r = r0
        receding_count = 0

        if integrator in ("verlet", "yoshida4"):
            drift, kick = make_drift_kick(m1, m2, q1, q2, debye_length)

        for i in range(1, n_steps + 1):
            if integrator == "rk4":
                s = step_rk4(s, dt, f)
            elif integrator == "euler":
                s = step_euler(s, dt, f)
            elif integrator == "verlet":
                s = step_verlet(s, dt, drift, kick)
            elif integrator == "yoshida4":
                s = step_yoshida4(s, dt, drift, kick)
            else:
                raise ValueError(integrator)

            Ys[i] = s
            Ts[i] = i * dt

            r = relative_distance(s)
            if stop_when_receding:
                if r > last_r:
                    receding_count += 1
                else:
                    receding_count = 0
                if receding_count > 50 and r > r0:
                    Ts = Ts[: i + 1]
                    Ys = Ys[: i + 1]
                    break
                last_r = r

    # diagnostics
    E = np.array([total_energy(s, m1, m2, q1, q2) for s in Ys])
    P = np.array([total_momentum(s) for s in Ys])
    Ds = np.linalg.norm(Ys[:, 0:3] - Ys[:, 6:9], axis=1)
    idx = int(np.argmin(Ds))
    return SimResult(t=Ts, states=Ys, energy=E, momentum=P,
                     r_min=float(Ds[idx]), r_min_idx=idx,
                     integrator=integrator)

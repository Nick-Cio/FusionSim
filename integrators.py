"""Time integrators for the two-body problem.

Implemented:
    - Symplectic Euler (1st order, drift-kick)
    - Velocity Verlet (2nd order, symplectic)
    - Classical RK4 (4th order, non-symplectic)
    - Adaptive Dormand-Prince RK45 with PI step control
    - Yoshida 4th-order symplectic (composition of leapfrog steps)

All take a `deriv_fn(state) -> dy/dt` for non-symplectic methods, and
a (drift_fn, kick_fn) pair for symplectic methods.
"""
from __future__ import annotations
import numpy as np
from typing import Callable

State = np.ndarray
Deriv = Callable[[State], State]


# ---------------------------------------------------------------------------
# Non-symplectic methods (operate on full state via deriv_fn)
# ---------------------------------------------------------------------------

def step_euler(state: State, dt: float, f: Deriv) -> State:
    return state + dt * f(state)


def step_rk4(state: State, dt: float, f: Deriv) -> State:
    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# Dormand-Prince 5(4) coefficients
_DP_C = np.array([0, 1/5, 3/10, 4/5, 8/9, 1, 1])
_DP_A = [
    [],
    [1/5],
    [3/40, 9/40],
    [44/45, -56/15, 32/9],
    [19372/6561, -25360/2187, 64448/6561, -212/729],
    [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
    [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84],
]
_DP_B5 = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0])
_DP_B4 = np.array([5179/57600, 0, 7571/16695, 393/640,
                   -92097/339200, 187/2100, 1/40])


def step_dopri45(state: State, dt: float, f: Deriv):
    """One Dormand-Prince step. Returns (state5, err_state)."""
    k = [None] * 7
    k[0] = f(state)
    for i in range(1, 7):
        s = state.copy()
        for j, a in enumerate(_DP_A[i]):
            s = s + dt * a * k[j]
        k[i] = f(s)
    K = np.stack(k)                                  # (7, n)
    y5 = state + dt * (_DP_B5 @ K)
    y4 = state + dt * (_DP_B4 @ K)
    return y5, (y5 - y4)


def integrate_adaptive(state0, t_end, f, rtol=1e-9, atol=1e-12,
                       dt_init=1e-22, dt_max=1e-15, max_steps=2_000_000,
                       stop_predicate=None):
    """Adaptive RK45 with PI step controller."""
    t = 0.0
    state = state0.copy()
    dt = dt_init
    Ts, Ys = [t], [state.copy()]
    prev_err = 1.0

    for _ in range(max_steps):
        if t >= t_end:
            break
        if t + dt > t_end:
            dt = t_end - t

        y_new, err_vec = step_dopri45(state, dt, f)
        sc = atol + rtol * np.maximum(np.abs(state), np.abs(y_new))
        err = float(np.sqrt(np.mean((err_vec / sc) ** 2)))

        if err <= 1.0 or dt < 1e-30:
            t += dt
            state = y_new
            Ts.append(t); Ys.append(state.copy())
            if stop_predicate is not None and stop_predicate(state):
                break
            # PI controller
            factor = 0.9 * err ** (-0.7 / 5) * prev_err ** (0.4 / 5) if err > 0 else 5.0
            factor = min(5.0, max(0.2, factor))
            dt = min(dt * factor, dt_max)
            prev_err = max(err, 1e-10)
        else:
            factor = max(0.1, 0.9 * err ** (-1.0 / 5))
            dt *= factor

    return np.array(Ts), np.stack(Ys)


# ---------------------------------------------------------------------------
# Symplectic methods (drift = update positions from p; kick = update p from x)
# ---------------------------------------------------------------------------

def step_verlet(state: State, dt: float,
                drift: Callable[[State, float], State],
                kick:  Callable[[State, float], State]) -> State:
    """Velocity-Verlet via kick-drift-kick (KDK) leapfrog."""
    s = kick(state, dt / 2)
    s = drift(s, dt)
    s = kick(s, dt / 2)
    return s


# Yoshida 4th-order symplectic: a triple of leapfrog steps with
# carefully chosen sub-step sizes. Coefficients from Yoshida (1990).
_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W0 = 1.0 - 2.0 * _W1
_YO_C = [_W1 / 2, (_W0 + _W1) / 2, (_W0 + _W1) / 2, _W1 / 2]
_YO_D = [_W1, _W0, _W1]


def step_yoshida4(state: State, dt: float, drift, kick) -> State:
    s = state
    s = drift(s, _YO_C[0] * dt)
    s = kick (s, _YO_D[0] * dt)
    s = drift(s, _YO_C[1] * dt)
    s = kick (s, _YO_D[1] * dt)
    s = drift(s, _YO_C[2] * dt)
    s = kick (s, _YO_D[2] * dt)
    s = drift(s, _YO_C[3] * dt)
    return s


# ---------------------------------------------------------------------------
# Drift / kick for relativistic two-body
# ---------------------------------------------------------------------------

def make_drift_kick(m1, m2, q1, q2, debye_length=None):
    from dynamics import velocity_from_momentum, coulomb_force

    def drift(s, h):
        out = s.copy()
        out[0:3] += h * velocity_from_momentum(s[3:6], m1)
        out[6:9] += h * velocity_from_momentum(s[9:12], m2)
        return out

    def kick(s, h):
        out = s.copy()
        F1 = coulomb_force(s[0:3], s[6:9], q1, q2, debye_length)
        out[3:6]  += h * F1
        out[9:12] -= h * F1
        return out

    return drift, kick

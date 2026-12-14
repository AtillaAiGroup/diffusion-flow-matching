"""Fixed-step ODE solvers for the rectified-flow velocity field.

Three classical explicit Runge--Kutta methods are provided so that
solver *order* can be studied honestly at equal step count and at
equal number of function evaluations (NFE):

===========  =======  ============
method       order    NFE / step
===========  =======  ============
``euler``    1        1
``heun``     2        2
``rk4``      4        4
===========  =======  ============

Heun's method (explicit trapezoid) applies its corrector on *every*
step, including the last one.  All solvers integrate from ``t0`` to
``t1`` and therefore also run backwards (``t1 < t0``), which the ODE
log-likelihood estimator in :mod:`.diagnostics` relies on.
"""
from __future__ import annotations

from typing import Callable, List, Literal, Optional, Sequence, Tuple, Union

Vector = List[float]
Derivative = Callable[[float, Sequence[float]], Sequence[float]]
SolverName = Literal["euler", "heun", "rk4"]

SOLVERS: Tuple[SolverName, ...] = ("euler", "heun", "rk4")
_ORDER = {"euler": 1, "heun": 2, "rk4": 4}
_NFE_PER_STEP = {"euler": 1, "heun": 2, "rk4": 4}


def solver_order(method: SolverName) -> int:
    """Classical convergence order of ``method`` (1, 2 or 4)."""
    if method not in _ORDER:
        raise ValueError(f"method must be one of {SOLVERS}, got {method!r}")
    return _ORDER[method]


def solver_nfe(method: SolverName, steps: int) -> int:
    """Number of derivative evaluations for ``steps`` steps of ``method``."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if method not in _NFE_PER_STEP:
        raise ValueError(f"method must be one of {SOLVERS}, got {method!r}")
    return _NFE_PER_STEP[method] * steps


def _add(x: Sequence[float], dt: float, v: Sequence[float]) -> Vector:
    return [xj + dt * vj for xj, vj in zip(x, v)]


def integrate(
    derivative: Derivative,
    x0: Sequence[float],
    t0: float = 0.0,
    t1: float = 1.0,
    steps: int = 20,
    method: SolverName = "euler",
    return_trajectory: bool = False,
) -> Union[Vector, Tuple[Vector, List[Vector]]]:
    """Integrate ``dx/dt = derivative(t, x)`` from ``t0`` to ``t1``.

    Args:
        derivative: Callable ``(t, x) -> dx/dt`` with the same length as ``x``.
        x0: Initial state.
        t0: Start time.
        t1: End time; may be smaller than ``t0`` (backward integration).
        steps: Number of fixed steps (``>= 1``).
        method: ``"euler"``, ``"heun"`` or ``"rk4"``.
        return_trajectory: Also return the ``steps + 1`` states visited,
            including both endpoints.

    Returns:
        The final state, or ``(final_state, trajectory)`` when
        ``return_trajectory`` is true.
    """
    if method not in SOLVERS:
        raise ValueError(f"method must be one of {SOLVERS}, got {method!r}")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if not x0:
        raise ValueError("x0 must be non-empty")
    dt = (t1 - t0) / steps
    x: Vector = [float(v) for v in x0]
    trajectory: List[Vector] = [list(x)]
    for k in range(steps):
        t = t0 + k * dt
        if method == "euler":
            x = _add(x, dt, derivative(t, x))
        elif method == "heun":
            v1 = derivative(t, x)
            v2 = derivative(t + dt, _add(x, dt, v1))
            x = [xj + 0.5 * dt * (a + b) for xj, a, b in zip(x, v1, v2)]
        else:  # rk4
            k1 = derivative(t, x)
            k2 = derivative(t + 0.5 * dt, _add(x, 0.5 * dt, k1))
            k3 = derivative(t + 0.5 * dt, _add(x, 0.5 * dt, k2))
            k4 = derivative(t + dt, _add(x, dt, k3))
            x = [xj + dt * (a + 2.0 * b + 2.0 * c + d) / 6.0
                 for xj, a, b, c, d in zip(x, k1, k2, k3, k4)]
        trajectory.append(list(x))
    if return_trajectory:
        return x, trajectory
    return x

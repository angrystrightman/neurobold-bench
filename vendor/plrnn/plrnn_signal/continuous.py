"""Fixed-step numerical primitives for supported continuous-time dynamics."""

from __future__ import annotations

import numpy as np

from .config import LorenzDynamics, VanDerPolDynamics


ContinuousDynamics = LorenzDynamics | VanDerPolDynamics


def vector_field(dynamics: ContinuousDynamics, state: np.ndarray) -> np.ndarray:
    """Evaluate the configured autonomous vector field at one state."""

    value = np.asarray(state, dtype=np.float64)
    if isinstance(dynamics, LorenzDynamics):
        x, y, z = value
        return np.array(
            [
                dynamics.sigma * (y - x),
                x * (dynamics.rho - z) - y,
                x * y - dynamics.beta * z,
            ],
            dtype=np.float64,
        )
    x, velocity = value
    return np.array(
        [
            velocity,
            dynamics.mu * (1.0 - x * x) * velocity
            - dynamics.omega * dynamics.omega * x,
        ],
        dtype=np.float64,
    )


def jacobian(dynamics: ContinuousDynamics, state: np.ndarray) -> np.ndarray:
    """Evaluate the analytic state Jacobian of a supported vector field."""

    value = np.asarray(state, dtype=np.float64)
    if isinstance(dynamics, LorenzDynamics):
        x, y, z = value
        return np.array(
            [
                [-dynamics.sigma, dynamics.sigma, 0.0],
                [dynamics.rho - z, -1.0, -x],
                [y, x, -dynamics.beta],
            ],
            dtype=np.float64,
        )
    x, velocity = value
    return np.array(
        [
            [0.0, 1.0],
            [
                -2.0 * dynamics.mu * x * velocity
                - dynamics.omega * dynamics.omega,
                dynamics.mu * (1.0 - x * x),
            ],
        ],
        dtype=np.float64,
    )


def rk4_step(
    dynamics: ContinuousDynamics,
    state: np.ndarray,
    *,
    dt: float,
    substeps: int = 1,
) -> np.ndarray:
    """Advance one output interval with classical fixed-step RK4."""

    current = np.asarray(state, dtype=np.float64).copy()
    step_size = dt / substeps
    for _ in range(substeps):
        k1 = vector_field(dynamics, current)
        k2 = vector_field(dynamics, current + 0.5 * step_size * k1)
        k3 = vector_field(dynamics, current + 0.5 * step_size * k2)
        k4 = vector_field(dynamics, current + step_size * k3)
        current += step_size * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return current


def rk4_tangent_step(
    dynamics: ContinuousDynamics,
    state: np.ndarray,
    tangent: np.ndarray,
    *,
    dt: float,
    substeps: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance a state and tangent vector through the same RK4 stages."""

    current_state = np.asarray(state, dtype=np.float64).copy()
    current_tangent = np.asarray(tangent, dtype=np.float64).copy()
    step_size = dt / substeps
    for _ in range(substeps):
        k1_state = vector_field(dynamics, current_state)
        k1_tangent = jacobian(dynamics, current_state) @ current_tangent

        stage_state = current_state + 0.5 * step_size * k1_state
        stage_tangent = current_tangent + 0.5 * step_size * k1_tangent
        k2_state = vector_field(dynamics, stage_state)
        k2_tangent = jacobian(dynamics, stage_state) @ stage_tangent

        stage_state = current_state + 0.5 * step_size * k2_state
        stage_tangent = current_tangent + 0.5 * step_size * k2_tangent
        k3_state = vector_field(dynamics, stage_state)
        k3_tangent = jacobian(dynamics, stage_state) @ stage_tangent

        stage_state = current_state + step_size * k3_state
        stage_tangent = current_tangent + step_size * k3_tangent
        k4_state = vector_field(dynamics, stage_state)
        k4_tangent = jacobian(dynamics, stage_state) @ stage_tangent

        current_state += step_size * (
            k1_state + 2.0 * k2_state + 2.0 * k3_state + k4_state
        ) / 6.0
        current_tangent += step_size * (
            k1_tangent + 2.0 * k2_tangent + 2.0 * k3_tangent + k4_tangent
        ) / 6.0
    return current_state, current_tangent

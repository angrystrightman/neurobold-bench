"""Latent-state simulation on the exact sampled OU model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .author_fit import ModelParameters
from .config import SimulationSpec
from .dynamics import discretize_ou


class SimulationError(RuntimeError):
    """A structured simulation failure before an invalid sample is retained."""

    def __init__(
        self,
        message: str,
        *,
        trial_index: int | None = None,
        step_index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.trial_index = trial_index
        self.step_index = step_index


@dataclass(frozen=True)
class LatentSimulation:
    latent_state_full: np.ndarray
    latent_state: np.ndarray
    initial_state: np.ndarray
    process_innovation: np.ndarray
    transition_matrix: np.ndarray
    discrete_process_covariance: np.ndarray
    time_full_s: np.ndarray
    time_analysis_s: np.ndarray
    burn_in_steps: int
    seed_map: dict[str, object]


def _integer_steps(value: float, dt: float, name: str) -> int:
    ratio = value / dt
    rounded = int(round(ratio))
    if not np.isclose(ratio, rounded, rtol=0.0, atol=1e-12):
        raise SimulationError(f"{name} must be an integer multiple of internal_dt_s")
    return rounded


def _covariance_factor(covariance: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
    scale = max(float(np.max(np.abs(covariance))), 1.0)
    if values[0] < -1e-10 * scale:
        raise SimulationError("covariance factorization received a non-PSD matrix")
    return np.ascontiguousarray(vectors * np.sqrt(np.maximum(values, 0.0)))


def simulate_latent(
    model: ModelParameters,
    spec: SimulationSpec,
    *,
    initial_states: np.ndarray | None = None,
    process_innovations: np.ndarray | None = None,
) -> LatentSimulation:
    """Generate latent trajectories, optionally replaying realized innovations."""
    analysis_steps = _integer_steps(
        spec.duration_s, spec.internal_dt_s, "duration_s"
    )
    burn_steps = _integer_steps(spec.burn_in_s, spec.internal_dt_s, "burn_in_s")
    total_steps = burn_steps + analysis_steps
    if total_steps < 1:
        raise SimulationError("simulation must contain at least one state sample")

    n = model.A.shape[0]
    transition, discrete_covariance = discretize_ou(
        model.A, model.process_covariance, spec.internal_dt_s
    )
    root = np.random.SeedSequence(spec.seed)
    initial_seed, process_seed = root.spawn(2)
    initial_rng = np.random.Generator(np.random.PCG64(initial_seed))
    process_rng = np.random.Generator(np.random.PCG64(process_seed))

    if initial_states is None:
        if spec.initial_state == "stationary":
            factor = _covariance_factor(model.stationary_covariance)
            initial = initial_rng.standard_normal((spec.trials, n)) @ factor.T
        else:
            vector = np.asarray(spec.initial_state, dtype=np.float64)
            if vector.shape != (n,):
                raise SimulationError("initial_state length must match model dimension")
            initial = np.repeat(vector[None, :], spec.trials, axis=0)
    else:
        initial = np.ascontiguousarray(np.asarray(initial_states, dtype=np.float64))
        if initial.shape != (spec.trials, n):
            raise SimulationError(
                f"initial_states must have shape {(spec.trials, n)}"
            )

    if process_innovations is None:
        process_factor = _covariance_factor(discrete_covariance)
        white = process_rng.standard_normal((spec.trials, total_steps - 1, n))
        innovations = white @ process_factor.T
    else:
        innovations = np.ascontiguousarray(
            np.asarray(process_innovations, dtype=np.float64)
        )
        expected = (spec.trials, total_steps - 1, n)
        if innovations.shape != expected:
            raise SimulationError(f"process_innovations must have shape {expected}")

    state = np.empty((spec.trials, total_steps, n), dtype=np.float64)
    state[:, 0] = initial
    for trial_index in range(spec.trials):
        if (
            not np.isfinite(state[trial_index, 0]).all()
            or np.max(np.abs(state[trial_index, 0])) > spec.max_abs_state
        ):
            raise SimulationError(
                "initial state exceeds max_abs_state or is non-finite",
                trial_index=trial_index,
                step_index=0,
            )
        for step_index in range(1, total_steps):
            candidate = (
                transition @ state[trial_index, step_index - 1]
                + innovations[trial_index, step_index - 1]
            )
            if (
                not np.isfinite(candidate).all()
                or np.max(np.abs(candidate)) > spec.max_abs_state
            ):
                raise SimulationError(
                    "latent state exceeds max_abs_state or is non-finite",
                    trial_index=trial_index,
                    step_index=step_index,
                )
            state[trial_index, step_index] = candidate

    time_full = (np.arange(total_steps, dtype=np.float64) - burn_steps) * spec.internal_dt_s
    time_analysis = np.arange(analysis_steps, dtype=np.float64) * spec.internal_dt_s
    return LatentSimulation(
        latent_state_full=state,
        latent_state=np.ascontiguousarray(state[:, burn_steps:]),
        initial_state=np.ascontiguousarray(initial),
        process_innovation=np.ascontiguousarray(innovations),
        transition_matrix=transition,
        discrete_process_covariance=discrete_covariance,
        time_full_s=time_full,
        time_analysis_s=time_analysis,
        burn_in_steps=burn_steps,
        seed_map={
            "algorithm": "PCG64",
            "root_seed": spec.seed,
            "initial_spawn_key": list(initial_seed.spawn_key),
            "process_spawn_key": list(process_seed.spawn_key),
        },
    )


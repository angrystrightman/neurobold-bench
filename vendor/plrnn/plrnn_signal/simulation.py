"""Unified forward simulation for discrete and continuous latent dynamics."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import UTC, datetime
from time import perf_counter
from typing import Mapping

import numpy as np

from .config import (
    BoldObservation,
    DirectObservation,
    GeneratorConfig,
    PLRNNDynamics,
)
from .continuous import rk4_step, vector_field
from .observation import apply_bold_observation


BASE_ARRAY_NAMES = (
    "time",
    "transition_mean",
    "latent_state",
    "process_noise",
    "counterfactual_state",
    "inputs",
)


@dataclass(frozen=True, slots=True)
class SimulationResult:
    time: np.ndarray
    transition_mean: np.ndarray
    latent_state: np.ndarray
    process_noise: np.ndarray
    counterfactual_state: np.ndarray
    inputs: np.ndarray
    burn_in: int
    vector_field: np.ndarray | None = None
    observation_mean: np.ndarray | None = None
    observation_noise: np.ndarray | None = None
    signal: np.ndarray | None = None
    bold_convolution: np.ndarray | None = None
    nuisance_component: np.ndarray | None = None
    hrf: np.ndarray | None = None
    status: str = "completed"
    stop_reason: str | None = None
    failed_step: int | None = None
    axis_order: tuple[str, str, str] = ("trial", "time", "dimension")
    started_at_utc: str | None = None
    duration_seconds: float | None = None

    @property
    def array_names(self) -> tuple[str, ...]:
        names = list(BASE_ARRAY_NAMES)
        for name in (
            "vector_field",
            "observation_mean",
            "observation_noise",
            "signal",
            "bold_convolution",
            "nuisance_component",
            "hrf",
        ):
            if getattr(self, name) is not None:
                names.append(name)
        return tuple(names)

    def retained(self, name: str) -> np.ndarray:
        if name not in self.array_names:
            raise KeyError(f"unknown simulation array: {name}")
        value = getattr(self, name)
        if name == "hrf":
            return value
        if name == "time":
            return value[self.burn_in :]
        return value[:, self.burn_in :]

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name in self.array_names
        }


def _sample_noise(
    rng: np.random.Generator,
    covariance: np.ndarray,
    shape: tuple[int, int, int],
) -> np.ndarray:
    trials, time, dimension = shape
    return rng.multivariate_normal(
        np.zeros(dimension, dtype=np.float64), covariance, size=(trials, time)
    )


def _innovation(
    innovations: Mapping[str, np.ndarray] | None,
    key: str,
    expected_shape: tuple[int, int, int],
    rng: np.random.Generator,
    covariance: np.ndarray,
) -> np.ndarray:
    if innovations is None or key not in innovations:
        return _sample_noise(rng, covariance, expected_shape)
    value = np.asarray(innovations[key], dtype=np.float64)
    if value.shape != expected_shape:
        raise ValueError(f"{key} innovations must have shape {expected_shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{key} innovations must contain only finite values")
    return value.copy()


def _broadcast_inputs(config: GeneratorConfig, total: int) -> np.ndarray:
    spec = config.simulation
    if not isinstance(config.dynamics, PLRNNDynamics):
        return np.zeros((spec.trials, total, 0), dtype=np.float64)
    input_dim = config.dynamics.C.shape[1]
    if spec.inputs is None:
        return np.zeros((spec.trials, total, input_dim), dtype=np.float64)
    if spec.inputs.ndim == 2:
        return np.broadcast_to(spec.inputs, (spec.trials, total, input_dim)).copy()
    return spec.inputs.copy()


def _state_stop_reason(state: np.ndarray, max_abs_state: float) -> str | None:
    if not np.all(np.isfinite(state)):
        return "non_finite_state"
    if np.any(np.abs(state) > max_abs_state):
        return "max_abs_state_exceeded"
    return None


def _activate(state: np.ndarray, activation: str) -> np.ndarray:
    return state if activation == "identity" else np.maximum(state, 0.0)


def simulate(
    config: GeneratorConfig,
    innovations: Mapping[str, np.ndarray] | None = None,
) -> SimulationResult:
    """Simulate all trials, retaining innovations needed for exact replay."""

    started_at_utc = datetime.now(UTC).isoformat()
    started = perf_counter()
    dynamics = config.dynamics
    spec = config.simulation
    total = spec.burn_in + spec.steps
    if isinstance(dynamics, PLRNNDynamics):
        latent_dim = dynamics.mu0.size
        process_covariance = dynamics.Sigma
    else:
        latent_dim = dynamics.initial_state.size
        process_covariance = dynamics.process_covariance
    observation_dim = 0 if config.observation is None else config.observation.B.shape[0]
    inputs = _broadcast_inputs(config, total)
    time = np.arange(total, dtype=np.float64)
    if not isinstance(dynamics, PLRNNDynamics):
        time *= spec.dt

    process_seed, observation_seed = np.random.SeedSequence(spec.seed).spawn(2)
    process_noise = _innovation(
        innovations,
        "process",
        (spec.trials, total, latent_dim),
        np.random.Generator(np.random.PCG64(process_seed)),
        process_covariance,
    )
    observation_noise = None
    if config.observation is not None:
        observation_noise = _innovation(
            innovations,
            "observation",
            (spec.trials, total, observation_dim),
            np.random.Generator(np.random.PCG64(observation_seed)),
            config.observation.Gamma,
        )

    transition_mean = np.empty((spec.trials, total, latent_dim), dtype=np.float64)
    latent_state = np.empty_like(transition_mean)
    counterfactual_state = np.empty_like(transition_mean)
    sampled_vector_field = (
        None if isinstance(dynamics, PLRNNDynamics) else np.empty_like(transition_mean)
    )
    completed = 0
    stop_reason: str | None = None
    failed_step: int | None = None

    for time_index in range(total):
        current_input = inputs[:, time_index, :]
        with np.errstate(over="ignore", invalid="ignore"):
            if isinstance(dynamics, PLRNNDynamics):
                input_effect = current_input @ dynamics.C.T
                if time_index == 0:
                    transition_mean[:, time_index, :] = dynamics.mu0 + input_effect
                    counterfactual_state[:, time_index, :] = dynamics.mu0 + input_effect
                else:
                    previous = latent_state[:, time_index - 1, :]
                    transition_mean[:, time_index, :] = (
                        previous @ dynamics.A.T
                        + _activate(previous, dynamics.activation) @ dynamics.W.T
                        + dynamics.h
                        + input_effect
                    )
                    previous_counterfactual = counterfactual_state[:, time_index - 1, :]
                    counterfactual_state[:, time_index, :] = (
                        previous_counterfactual @ dynamics.A.T
                        + _activate(previous_counterfactual, dynamics.activation)
                        @ dynamics.W.T
                        + dynamics.h
                        + input_effect
                    )
            else:
                if time_index == 0:
                    transition_mean[:, time_index, :] = dynamics.initial_state
                    counterfactual_state[:, time_index, :] = dynamics.initial_state
                else:
                    for trial_index in range(spec.trials):
                        transition_mean[trial_index, time_index, :] = rk4_step(
                            dynamics,
                            latent_state[trial_index, time_index - 1, :],
                            dt=spec.dt,
                            substeps=spec.substeps,
                        )
                        counterfactual_state[trial_index, time_index, :] = rk4_step(
                            dynamics,
                            counterfactual_state[trial_index, time_index - 1, :],
                            dt=spec.dt,
                            substeps=spec.substeps,
                        )

            candidate = (
                transition_mean[:, time_index, :] + process_noise[:, time_index, :]
            )
        if not isinstance(dynamics, PLRNNDynamics):
            counterfactual_reason = _state_stop_reason(
                counterfactual_state[:, time_index, :], spec.max_abs_state
            )
            if counterfactual_reason is not None:
                stop_reason = f"counterfactual_{counterfactual_reason}"
                failed_step = time_index
                break
        stop_reason = _state_stop_reason(candidate, spec.max_abs_state)
        if stop_reason is not None:
            failed_step = time_index
            break
        if sampled_vector_field is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                for trial_index in range(spec.trials):
                    sampled_vector_field[trial_index, time_index, :] = vector_field(
                        dynamics, candidate[trial_index]
                    )
            if not np.all(np.isfinite(sampled_vector_field[:, time_index, :])):
                stop_reason = "non_finite_vector_field"
                failed_step = time_index
                break
        latent_state[:, time_index, :] = candidate
        completed = time_index + 1

    array_slice = (slice(None), slice(0, completed), slice(None))
    latent_state = latent_state[array_slice].copy()
    transition_mean = transition_mean[array_slice].copy()
    counterfactual_state = counterfactual_state[array_slice].copy()
    inputs = inputs[:, :completed, :].copy()
    time = time[:completed].copy()
    if sampled_vector_field is not None:
        sampled_vector_field = sampled_vector_field[array_slice].copy()
    realized_observation_noise = (
        None if observation_noise is None else observation_noise[:, :completed, :]
    )
    observation_mean = None
    signal = None
    bold_convolution = None
    nuisance_component = None
    hrf = None
    if isinstance(config.observation, DirectObservation):
        observation_mean = (
            _activate(latent_state, config.observation.state_transform)
            @ config.observation.B.T
        )
        signal = observation_mean + realized_observation_noise
    elif isinstance(config.observation, BoldObservation):
        bold = apply_bold_observation(
            latent_state,
            config.observation.model_copy(
                update={"nuisance": config.observation.nuisance[..., :completed, :]}
            ),
            observation_noise=realized_observation_noise,
        )
        hrf = bold.hrf
        bold_convolution = bold.bold_convolution
        observation_mean = bold.observation_mean
        nuisance_component = bold.nuisance_component
        signal = bold.signal

    return SimulationResult(
        time=time,
        transition_mean=transition_mean,
        latent_state=latent_state,
        process_noise=process_noise,
        counterfactual_state=counterfactual_state,
        inputs=inputs,
        vector_field=sampled_vector_field,
        observation_mean=observation_mean,
        observation_noise=observation_noise,
        signal=signal,
        burn_in=min(spec.burn_in, completed),
        bold_convolution=bold_convolution,
        nuisance_component=nuisance_component,
        hrf=hrf,
        status="completed" if stop_reason is None else "failed",
        stop_reason=stop_reason,
        failed_step=failed_step,
        started_at_utc=started_at_utc,
        duration_seconds=perf_counter() - started,
    )

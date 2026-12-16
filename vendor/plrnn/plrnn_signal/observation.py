"""Observation operators, including the released SPM-compatible HRF."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln

from .config import BoldObservation


@dataclass(frozen=True, slots=True)
class BoldObservationResult:
    """Deterministic components of a BOLD observation for a latent path."""

    hrf: np.ndarray
    bold_convolution: np.ndarray
    observation_mean: np.ndarray
    nuisance_component: np.ndarray
    observation_noise: np.ndarray
    signal: np.ndarray


def _gamma_pdf_rate(x: np.ndarray, shape: float, rate: float) -> np.ndarray:
    values = np.zeros_like(x, dtype=np.float64)
    positive = x > 0
    values[positive] = np.exp(
        (shape - 1.0) * np.log(x[positive])
        + shape * np.log(rate)
        - rate * x[positive]
        - gammaln(shape)
    )
    if shape == 1.0:
        values[x == 0] = rate
    return values


def spm_hrf(
    tr: float,
    params: Sequence[float] | np.ndarray = (6.0, 16.0, 1.0, 1.0, 6.0, 0.0, 32.0),
) -> np.ndarray:
    """Return the SPM HRF sampled at ``tr`` using microtime resolution 16."""

    parameters = np.asarray(params, dtype=np.float64)
    if parameters.shape != (7,):
        raise ValueError("hrf_params must contain seven values")
    microtime_resolution = 16
    dt = tr / microtime_resolution
    microtime = (
        np.arange(np.ceil(parameters[6] / dt) + 1, dtype=np.float64)
        - parameters[5] / dt
    )
    response = _gamma_pdf_rate(
        microtime, parameters[0] / parameters[2], dt / parameters[2]
    ) - _gamma_pdf_rate(
        microtime, parameters[1] / parameters[3], dt / parameters[3]
    ) / parameters[4]
    indices = (
        np.arange(np.floor(parameters[6] / tr) + 1, dtype=np.int64)
        * microtime_resolution
    )
    sampled = response[indices]
    normalizer = sampled.sum()
    if not np.isfinite(normalizer) or abs(normalizer) < np.finfo(float).eps:
        raise ValueError("hrf_params produce a non-normalizable response")
    return sampled / normalizer


def apply_bold_observation(
    latent_state: np.ndarray,
    observation: BoldObservation,
    *,
    observation_noise: np.ndarray,
) -> BoldObservationResult:
    """Apply the configured BOLD operator without sampling hidden randomness."""

    latent = np.asarray(latent_state, dtype=np.float64)
    if latent.ndim != 3:
        raise ValueError("latent_state must have shape (trial, time, latent dimension)")
    if not np.all(np.isfinite(latent)):
        raise ValueError("latent_state must contain only finite values")
    trials, time_steps, latent_dimension = latent.shape
    if observation.B.shape[1] != latent_dimension:
        raise ValueError("B latent dimension must match latent_state")

    noise = np.asarray(observation_noise, dtype=np.float64)
    expected_noise_shape = (trials, time_steps, observation.B.shape[0])
    if noise.ndim != 3:
        raise ValueError(
            "observation_noise must have shape (trial, time, observation dimension)"
        )
    if noise.shape != expected_noise_shape:
        raise ValueError(f"observation_noise must have shape {expected_noise_shape}")
    if not np.all(np.isfinite(noise)):
        raise ValueError("observation_noise must contain only finite values")

    nuisance = np.asarray(observation.nuisance, dtype=np.float64)
    if nuisance.shape[-2] != time_steps:
        raise ValueError("nuisance time axis must match latent_state")
    if nuisance.ndim == 2:
        nuisance = np.broadcast_to(
            nuisance, (trials, time_steps, observation.J.shape[1])
        )
    elif nuisance.shape[0] != trials:
        raise ValueError("nuisance trial axis must match latent_state")

    hrf = spm_hrf(observation.tr, observation.hrf_params)
    bold_convolution = np.empty_like(latent)
    for trial_index in range(trials):
        for state_index in range(latent_dimension):
            bold_convolution[trial_index, :, state_index] = np.convolve(
                latent[trial_index, :, state_index], hrf, mode="full"
            )[:time_steps]
    observation_mean = bold_convolution @ observation.B.T
    nuisance_component = nuisance @ observation.J.T
    signal = observation_mean + nuisance_component + noise
    return BoldObservationResult(
        hrf=hrf,
        bold_convolution=bold_convolution,
        observation_mean=observation_mean,
        nuisance_component=nuisance_component,
        observation_noise=noise.copy(),
        signal=signal,
    )

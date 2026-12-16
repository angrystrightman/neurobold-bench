"""Region-specific causal FIR observation and Gaussian observation noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class ObservationError(ValueError):
    pass


@dataclass(frozen=True)
class FIRResult:
    bold_noiseless: np.ndarray
    time_bold_s: np.ndarray
    sampled_internal_indices: np.ndarray


@dataclass(frozen=True)
class ObservationResult:
    observed_signal: np.ndarray
    observation_noise: np.ndarray
    observation_covariance: np.ndarray
    seed_map: dict[str, object]


def apply_fir(
    latent_state_full: np.ndarray,
    kernels: np.ndarray,
    *,
    burn_in_steps: int,
    tr_ratio: int,
    internal_dt_s: float,
) -> FIRResult:
    """Apply a diagonal, region-specific causal FIR and sample at the TR."""
    latent = np.asarray(latent_state_full, dtype=np.float64)
    hrf = np.asarray(kernels, dtype=np.float64)
    if latent.ndim != 3:
        raise ObservationError("latent_state_full must have trial/time/region axes")
    if hrf.ndim != 2 or hrf.shape[0] != latent.shape[2]:
        raise ObservationError("kernels must have shape (region, lag)")
    if not np.isfinite(latent).all() or not np.isfinite(hrf).all():
        raise ObservationError("latent state and kernels must be finite")
    if burn_in_steps < hrf.shape[1] - 1:
        raise ObservationError("FIR requires prehistory of at least kernel_length - 1")
    if tr_ratio < 1:
        raise ObservationError("tr_ratio must be positive")
    analysis_steps = latent.shape[1] - burn_in_steps
    indices = burn_in_steps + np.arange(0, analysis_steps, tr_ratio, dtype=np.int64)
    result = np.empty((latent.shape[0], indices.size, latent.shape[2]))
    for output_index, state_index in enumerate(indices):
        history = latent[:, state_index - hrf.shape[1] + 1 : state_index + 1, :]
        result[:, output_index, :] = np.einsum(
            "tlr,rl->tr", history[:, ::-1, :], hrf, optimize=True
        )
    return FIRResult(
        bold_noiseless=np.ascontiguousarray(result),
        time_bold_s=np.arange(indices.size, dtype=np.float64)
        * tr_ratio
        * internal_dt_s,
        sampled_internal_indices=indices,
    )


def _covariance_factor(covariance: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(covariance)
    scale = max(float(np.max(np.abs(covariance))), 1.0)
    if values[0] < -1e-10 * scale:
        raise ObservationError("observation covariance must be positive semidefinite")
    return vectors * np.sqrt(np.maximum(values, 0.0))


def observe_bold(
    bold_noiseless: np.ndarray,
    *,
    observation_covariance: np.ndarray | None = None,
    target_snr: float | None = None,
    seed: int,
    observation_noise: np.ndarray | None = None,
) -> ObservationResult:
    """Add Gaussian observation noise, or replay a realized noise array."""
    signal = np.asarray(bold_noiseless, dtype=np.float64)
    if signal.ndim != 3 or not np.isfinite(signal).all():
        raise ObservationError("bold_noiseless must be finite trial/time/region data")
    if (observation_covariance is None) == (target_snr is None):
        raise ObservationError("provide exactly one of covariance and target_snr")
    regions = signal.shape[2]
    if target_snr is not None:
        if not np.isfinite(target_snr) or target_snr <= 0.0:
            raise ObservationError("target_snr must be positive and finite")
        power = np.var(signal, axis=(0, 1), ddof=0)
        if np.any(power <= 0.0):
            raise ObservationError("target_snr is undefined for zero-variance BOLD")
        covariance = np.diag(power / target_snr)
    else:
        covariance = np.asarray(observation_covariance, dtype=np.float64)
        if covariance.shape != (regions, regions) or not np.isfinite(covariance).all():
            raise ObservationError("observation covariance has invalid shape or values")
        if not np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-12):
            raise ObservationError("observation covariance must be symmetric")
        covariance = 0.5 * (covariance + covariance.T)
    factor = _covariance_factor(covariance)
    root = np.random.SeedSequence(seed)
    child = root.spawn(4)[3]
    if observation_noise is None:
        rng = np.random.Generator(np.random.PCG64(child))
        noise = rng.standard_normal(signal.shape) @ factor.T
    else:
        noise = np.asarray(observation_noise, dtype=np.float64)
        if noise.shape != signal.shape or not np.isfinite(noise).all():
            raise ObservationError("observation_noise must match signal and be finite")
    observed = signal + noise
    return ObservationResult(
        observed_signal=np.ascontiguousarray(observed),
        observation_noise=np.ascontiguousarray(noise),
        observation_covariance=np.ascontiguousarray(covariance),
        seed_map={
            "algorithm": "PCG64",
            "root_seed": seed,
            "observation_spawn_key": list(child.spawn_key),
        },
    )

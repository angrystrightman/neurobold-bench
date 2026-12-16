"""Numerical diagnostics for saved latent-dynamics runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel
from scipy.io import loadmat

from .config import GeneratorConfig, PLRNNDynamics
from .continuous import rk4_tangent_step


class DiagnosticReport(BaseModel):
    status: str
    analysis_source: Literal["signal", "latent_state"]
    sampling_interval: float
    samples: int
    trials: int
    dimensions: int
    burn_in: int
    signal_mean: list[float] | None
    signal_variance: list[float] | None
    latent_mean: list[float]
    latent_variance: list[float]
    acf: list[list[float]]
    psd_frequency: list[float]
    psd_power: list[list[float]]
    correlation: list[list[float]]
    dominant_frequency: list[float]
    max_lyapunov: float | None
    reference_metrics: dict[str, float] | None = None


def _flatten_time(value: np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1, value.shape[-1])


def _acf(values: np.ndarray, max_lag: int = 40) -> np.ndarray:
    time_by_dimension = _flatten_time(values)
    lag_count = min(max_lag, time_by_dimension.shape[0] - 1) + 1
    output = np.zeros((time_by_dimension.shape[1], lag_count), dtype=np.float64)
    for dimension in range(time_by_dimension.shape[1]):
        series = time_by_dimension[:, dimension]
        centered = series - series.mean()
        denominator = float(centered @ centered)
        if denominator <= np.finfo(float).eps:
            output[dimension, 0] = 1.0
            continue
        for lag in range(lag_count):
            output[dimension, lag] = float(centered[: len(series) - lag] @ centered[lag:]) / denominator
    return output


def _periodogram(
    values: np.ndarray, sampling_interval: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    time_by_dimension = _flatten_time(values)
    centered = time_by_dimension - time_by_dimension.mean(axis=0, keepdims=True)
    spectrum = np.fft.rfft(centered, axis=0)
    power = (np.abs(spectrum) ** 2 / max(centered.shape[0], 1)).T
    frequency = np.fft.rfftfreq(centered.shape[0], d=sampling_interval)
    return frequency, power


def _correlation(values: np.ndarray) -> np.ndarray:
    time_by_dimension = _flatten_time(values)
    if time_by_dimension.shape[1] == 1:
        return np.ones((1, 1), dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.corrcoef(time_by_dimension, rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0)
    np.fill_diagonal(correlation, 1.0)
    return correlation


def _load_reference(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        value = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            key = "signal" if "signal" in archive.files else archive.files[0]
            value = archive[key]
    elif suffix == ".mat":
        payload = loadmat(path)
        candidates = [key for key in ("signal", "data", "X") if key in payload]
        if not candidates:
            raise ValueError("MAT reference must contain signal, data, or X")
        value = payload[candidates[0]]
        if np.asarray(value).ndim == 2 and value.shape[0] < value.shape[1]:
            value = value.T
    else:
        value = np.loadtxt(path, delimiter="," if suffix == ".csv" else None)
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim == 2:
        array = array[None, :, :]
    if array.ndim != 3:
        raise ValueError("reference must resolve to (time, dimension) or (trial, time, dimension)")
    return array


def _histogram_divergence(
    generated: np.ndarray,
    reference: np.ndarray,
    sampling_interval: float = 1.0,
) -> dict[str, float]:
    generated_flat = _flatten_time(generated)
    reference_flat = _flatten_time(reference)
    if generated_flat.shape[1] != reference_flat.shape[1]:
        raise ValueError("reference signal dimension does not match generated signal")
    center = reference_flat.mean(axis=0)
    scale = reference_flat.std(axis=0)
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    generated_z = (generated_flat - center) / scale
    reference_z = (reference_flat - center) / scale
    edges = np.arange(-4.0, 5.0, 1.0)
    generated_counts = []
    reference_counts = []
    for dimension in range(generated_flat.shape[1]):
        generated_counts.append(np.histogram(generated_z[:, dimension], bins=edges)[0])
        reference_counts.append(np.histogram(reference_z[:, dimension], bins=edges)[0])
    smoothing = 1e-6
    p = np.concatenate(reference_counts).astype(np.float64) + smoothing
    q = np.concatenate(generated_counts).astype(np.float64) + smoothing
    p /= p.sum()
    q /= q.sum()
    midpoint = 0.5 * (p + q)
    kl = float(np.sum(p * np.log(p / q)))
    js = float(0.5 * np.sum(p * np.log(p / midpoint)) + 0.5 * np.sum(q * np.log(q / midpoint)))
    if abs(kl) < 1e-15:
        kl = 0.0
    if abs(js) < 1e-15:
        js = 0.0
    generated_frequency, generated_power = _periodogram(generated, sampling_interval)
    reference_frequency, reference_power = _periodogram(reference, sampling_interval)
    interpolated_reference = np.stack(
        [
            np.interp(generated_frequency, reference_frequency, dimension_power)
            for dimension_power in reference_power
        ]
    )
    epsilon = 1e-12
    psd_log_rmse = float(
        np.sqrt(
            np.mean(
                (
                    np.log(generated_power + epsilon)
                    - np.log(interpolated_reference + epsilon)
                )
                ** 2
            )
        )
    )
    generated_correlation = _correlation(generated)
    reference_correlation = _correlation(reference)
    return {
        "kl_divergence": kl,
        "js_divergence": js,
        "histogram_min": -4.0,
        "histogram_max": 4.0,
        "histogram_bin_width": 1.0,
        "laplace_smoothing": smoothing,
        "mean_rmse": float(
            np.sqrt(np.mean((generated_flat.mean(0) - reference_flat.mean(0)) ** 2))
        ),
        "variance_rmse": float(
            np.sqrt(np.mean((generated_flat.var(0) - reference_flat.var(0)) ** 2))
        ),
        "psd_log_rmse": 0.0 if abs(psd_log_rmse) < 1e-15 else psd_log_rmse,
        "correlation_rmse": float(
            np.sqrt(np.mean((generated_correlation - reference_correlation) ** 2))
        ),
    }


def _max_lyapunov(config: GeneratorConfig, latent: np.ndarray) -> float | None:
    dynamics = config.dynamics
    if latent.shape[1] < 2:
        return None
    if not isinstance(dynamics, PLRNNDynamics):
        estimates: list[float] = []
        for trial in latent:
            state = trial[0].copy()
            tangent = np.ones(state.size, dtype=np.float64)
            tangent /= np.linalg.norm(tangent)
            log_growth = 0.0
            count = 0
            for _ in range(trial.shape[0] - 1):
                state, tangent = rk4_tangent_step(
                    dynamics,
                    state,
                    tangent,
                    dt=config.simulation.dt,
                    substeps=config.simulation.substeps,
                )
                norm = float(np.linalg.norm(tangent))
                if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
                    return None
                log_growth += np.log(norm)
                count += 1
                tangent /= norm
            estimates.append(log_growth / (count * config.simulation.dt))
        return float(np.mean(estimates))
    estimates: list[float] = []
    for trial in latent:
        tangent = np.ones(dynamics.mu0.size, dtype=np.float64)
        tangent /= np.linalg.norm(tangent)
        log_growth = 0.0
        count = 0
        for state in trial[:-1]:
            if dynamics.activation == "identity":
                active = np.ones_like(state)
            else:
                active = (state > 0).astype(np.float64)
            jacobian = dynamics.A + dynamics.W * active[np.newaxis, :]
            tangent = jacobian @ tangent
            norm = float(np.linalg.norm(tangent))
            if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
                return None
            log_growth += np.log(norm)
            count += 1
            tangent /= norm
        estimates.append(log_growth / count)
    return float(np.mean(estimates))


def diagnose_run(
    run_dir: str | Path,
    reference: str | Path | None = None,
) -> DiagnosticReport:
    """Compute retained-sample summary, temporal, spectral, and reference metrics."""

    directory = Path(run_dir)
    manifest: dict[str, Any] = json.loads(
        (directory / "manifest.json").read_text(encoding="utf-8")
    )
    burn_in = int(manifest["config"]["simulation"]["burn_in"])
    config = GeneratorConfig.model_validate(manifest["config"])
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:
        latent = archive["latent_state"][:, burn_in:, :]
        signal = archive["signal"][:, burn_in:, :] if "signal" in archive.files else None
        counterfactual = archive["counterfactual_state"][:, burn_in:, :]
    analysis_source = "signal" if signal is not None else "latent_state"
    analysis = signal if signal is not None else latent
    sampling_interval = config.simulation.dt or 1.0
    frequency, power = _periodogram(analysis, sampling_interval)
    if frequency.size > 1:
        dominant = frequency[1:][np.argmax(power[:, 1:], axis=1)]
    else:
        dominant = np.zeros(analysis.shape[2], dtype=np.float64)
    reference_metrics = None
    if reference is not None:
        reference_metrics = _histogram_divergence(
            analysis, _load_reference(Path(reference)), sampling_interval
        )
    lyapunov_source = latent if isinstance(config.dynamics, PLRNNDynamics) else counterfactual
    return DiagnosticReport(
        status=manifest["run_status"]["status"],
        analysis_source=analysis_source,
        sampling_interval=sampling_interval,
        samples=analysis.shape[1],
        trials=analysis.shape[0],
        dimensions=analysis.shape[2],
        burn_in=burn_in,
        signal_mean=None if signal is None else signal.mean(axis=(0, 1)).tolist(),
        signal_variance=None if signal is None else signal.var(axis=(0, 1)).tolist(),
        latent_mean=latent.mean(axis=(0, 1)).tolist(),
        latent_variance=latent.var(axis=(0, 1)).tolist(),
        acf=_acf(analysis).tolist(),
        psd_frequency=frequency.tolist(),
        psd_power=power.tolist(),
        correlation=_correlation(analysis).tolist(),
        dominant_frequency=dominant.tolist(),
        max_lyapunov=_max_lyapunov(config, lyapunov_source),
        reference_metrics=reference_metrics,
    )

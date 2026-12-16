"""Compact model and generated-signal diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import hilbert, welch
from scipy.io import loadmat
import h5py

from .artifact import load_generation


@dataclass(frozen=True)
class DiagnosticReport:
    analysis_source: str
    region_count: int
    bold_fc: np.ndarray
    latent_fc: np.ndarray
    empirical_latent_covariance: np.ndarray
    theoretical_latent_covariance: np.ndarray
    covariance_relative_error: float
    frequencies_hz: np.ndarray
    power_spectral_density: np.ndarray
    autocorrelation: np.ndarray
    autocorrelation_lag1: np.ndarray
    dynamic_fc_mean: np.ndarray | None
    synchronization_index: float
    metastability_index: float
    max_eigenvalue_real: float
    reference_fc: np.ndarray | None
    reference_fc_relative_error: float | None


def _flatten_trials(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array.reshape(-1, array.shape[-1]))


def _correlation(array: np.ndarray) -> np.ndarray:
    if array.shape[0] < 2:
        return np.eye(array.shape[1])
    result = np.corrcoef(array, rowvar=False)
    return np.nan_to_num(np.atleast_2d(result), nan=0.0)


def _json_array(array: np.ndarray | None) -> Any:
    return None if array is None else array.tolist()


def diagnose_generation(
    run_dir: str | Path, reference: str | Path | None = None
) -> DiagnosticReport:
    """Diagnose a saved run and persist a JSON summary."""
    directory = Path(run_dir).resolve()
    result = load_generation(directory)
    truth = result["ground_truth"]
    bold = np.asarray(result["observed_signal"], dtype=np.float64)
    latent = np.asarray(truth["latent_state"], dtype=np.float64)
    bold_flat = _flatten_trials(bold)
    latent_flat = _flatten_trials(latent)
    bold_fc = _correlation(bold_flat)
    latent_fc = _correlation(latent_flat)
    empirical_covariance = np.cov(latent_flat, rowvar=False, ddof=1)
    theoretical_covariance = np.asarray(truth["stationary_covariance"])
    covariance_error = float(
        np.linalg.norm(empirical_covariance - theoretical_covariance)
        / max(np.linalg.norm(theoretical_covariance), 1e-15)
    )
    tr_s = float(result["generation_config"]["simulation"]["tr_s"])
    frequencies, psd = welch(
        bold,
        fs=1.0 / tr_s,
        axis=1,
        nperseg=min(256, bold.shape[1]),
    )
    psd_mean = np.mean(psd, axis=0).T
    centered = bold_flat - np.mean(bold_flat, axis=0)
    numerator = np.sum(centered[:-1] * centered[1:], axis=0)
    denominator = np.sum(centered[:-1] ** 2, axis=0)
    lag1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    max_lag = min(100, bold.shape[1] - 1)
    autocorrelation_trials = []
    for trial in bold:
        trial_centered = trial - np.mean(trial, axis=0)
        lag_zero = np.sum(trial_centered**2, axis=0)
        autocorrelation_trials.append(
            np.stack(
                [
                    np.divide(
                        np.sum(
                            trial_centered[: trial.shape[0] - lag]
                            * trial_centered[lag:],
                            axis=0,
                        ),
                        lag_zero,
                        out=np.zeros_like(lag_zero),
                        where=lag_zero > 0,
                    )
                    for lag in range(max_lag + 1)
                ]
            )
        )
    autocorrelation = np.mean(autocorrelation_trials, axis=0)

    window = max(1, int(round(50.0 / tr_s)))
    step = max(1, int(round(25.0 / tr_s)))
    window_fcs = []
    for trial in bold:
        for start in range(0, trial.shape[0] - window + 1, step):
            window_fcs.append(_correlation(trial[start : start + window]))
    dynamic_fc = np.mean(window_fcs, axis=0) if window_fcs else None
    analytic = hilbert(bold, axis=1)
    order_parameter = np.abs(np.mean(np.exp(1j * np.angle(analytic)), axis=2))
    synchronization = float(np.mean(order_parameter))
    metastability = float(np.std(order_parameter, ddof=0))
    max_eigenvalue_real = float(
        np.max(np.linalg.eigvals(np.asarray(truth["A"])).real)
    )
    reference_fc = None
    reference_fc_error = None
    if reference is not None:
        reference_array = _load_reference(reference)
        if reference_array.ndim == 2:
            reference_array = reference_array[None, ...]
        if reference_array.ndim != 3 or reference_array.shape[-1] != bold.shape[-1]:
            raise ValueError("reference must have time/region or trial/time/region axes")
        reference_fc = _correlation(_flatten_trials(reference_array))
        reference_fc_error = float(
            np.linalg.norm(bold_fc - reference_fc)
            / max(np.linalg.norm(reference_fc), 1e-15)
        )
    report = DiagnosticReport(
        analysis_source="observed_signal",
        region_count=bold.shape[2],
        bold_fc=bold_fc,
        latent_fc=latent_fc,
        empirical_latent_covariance=np.atleast_2d(empirical_covariance),
        theoretical_latent_covariance=theoretical_covariance,
        covariance_relative_error=covariance_error,
        frequencies_hz=frequencies,
        power_spectral_density=psd_mean,
        autocorrelation=autocorrelation,
        autocorrelation_lag1=lag1,
        dynamic_fc_mean=dynamic_fc,
        synchronization_index=synchronization,
        metastability_index=metastability,
        max_eigenvalue_real=max_eigenvalue_real,
        reference_fc=reference_fc,
        reference_fc_relative_error=reference_fc_error,
    )
    payload = {
        "analysis_source": report.analysis_source,
        "region_count": report.region_count,
        "covariance_relative_error": report.covariance_relative_error,
        "bold_fc": _json_array(report.bold_fc),
        "latent_fc": _json_array(report.latent_fc),
        "frequencies_hz": _json_array(report.frequencies_hz),
        "power_spectral_density": _json_array(report.power_spectral_density),
        "autocorrelation": _json_array(report.autocorrelation),
        "autocorrelation_lag1": _json_array(report.autocorrelation_lag1),
        "dynamic_fc_mean": _json_array(report.dynamic_fc_mean),
        "synchronization_index": report.synchronization_index,
        "metastability_index": report.metastability_index,
        "max_eigenvalue_real": report.max_eigenvalue_real,
        "reference_fc": _json_array(report.reference_fc),
        "reference_fc_relative_error": report.reference_fc_relative_error,
        "dccov_window_s": 50.0,
        "dccov_step_s": 25.0,
    }
    (directory / "diagnostics.json").write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def _load_reference(path_like: str | Path) -> np.ndarray:
    path = Path(path_like).resolve()
    suffix = path.suffix.lower()
    if suffix == ".npy":
        value = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if len(archive.files) != 1:
                raise ValueError("reference NPZ must contain exactly one array")
            value = archive[archive.files[0]]
    elif suffix == ".mat":
        candidates = {
            key: item
            for key, item in loadmat(path, squeeze_me=True).items()
            if not key.startswith("__") and isinstance(item, np.ndarray)
        }
        if len(candidates) != 1:
            raise ValueError("reference MAT must contain exactly one numeric array")
        value = next(iter(candidates.values()))
    elif suffix in {".h5", ".hdf5"}:
        with h5py.File(path, "r") as handle:
            if "observed_signal" not in handle:
                raise ValueError("reference HDF5 requires observed_signal dataset")
            value = handle["observed_signal"][...]
    else:
        raise ValueError(f"unsupported reference format: {suffix}")
    array = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
    if not np.isfinite(array).all():
        raise ValueError("reference must be finite")
    return array

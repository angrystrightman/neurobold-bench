"""Transparent benchmark calibration decisions for generated run artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from .diagnostics import diagnose_run


class BenchmarkCalibrationReport(BaseModel):
    system: Literal["vdp", "lorenz"]
    status: Literal["PASS", "UNRESOLVED"]
    reasons: tuple[str, ...]
    plrnn_kl: float
    lds_kl: float
    plrnn_js: float
    lds_js: float
    plrnn_psd_log_rmse: float
    lds_psd_log_rmse: float
    max_lyapunov: float | None
    dominant_frequency: list[float]
    periodic_power_ratio: float
    leaf_occupancy: tuple[float, float] | None


def _load_retained_signal(run_dir: Path) -> tuple[np.ndarray, dict]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    burn_in = int(manifest["config"]["simulation"]["burn_in"])
    with np.load(run_dir / "arrays.npz", allow_pickle=False) as arrays:
        signal = arrays["signal"][:, burn_in:, :]
    return signal, manifest


def _periodic_power_ratio(power: list[list[float]]) -> float:
    values = np.asarray(power, dtype=np.float64)
    non_dc = values[:, 1:]
    denominator = non_dc.sum(axis=1)
    ratios = np.divide(
        non_dc.max(axis=1),
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(np.mean(ratios))


def _leaf_occupancy(signal: np.ndarray) -> tuple[float, float]:
    values = signal.reshape(-1, signal.shape[-1])
    centered = values - values.mean(axis=0, keepdims=True)
    if centered.shape[1] == 1:
        projection = centered[:, 0]
    else:
        _, _, vectors = np.linalg.svd(centered, full_matrices=False)
        projection = centered @ vectors[0]
    return float(np.mean(projection < 0)), float(np.mean(projection > 0))


def evaluate_benchmark(
    plrnn_run: str | Path,
    lds_run: str | Path,
    reference: str | Path,
    *,
    system: Literal["vdp", "lorenz"],
) -> BenchmarkCalibrationReport:
    """Apply the documented qualitative benchmark criteria without hiding failures."""

    plrnn_path = Path(plrnn_run)
    lds_path = Path(lds_run)
    plrnn = diagnose_run(plrnn_path, reference)
    lds = diagnose_run(lds_path, reference)
    signal, manifest = _load_retained_signal(plrnn_path)
    plrnn_reference = plrnn.reference_metrics or {}
    lds_reference = lds.reference_metrics or {}
    reasons: list[str] = []
    if manifest["run_status"]["status"] != "completed":
        reasons.append(f"PLRNN generation stopped: {manifest['run_status']['stop_reason']}")
    if not np.all(np.isfinite(signal)) or float(np.max(np.var(signal, axis=(0, 1)))) <= 1e-10:
        reasons.append("PLRNN signal is non-finite or degenerate")
    if plrnn_reference["kl_divergence"] >= lds_reference["kl_divergence"]:
        reasons.append("PLRNN state-space KL does not beat LDS")

    periodic_ratio = _periodic_power_ratio(plrnn.psd_power)
    occupancy = None
    if system == "vdp":
        if plrnn_reference["psd_log_rmse"] >= lds_reference["psd_log_rmse"]:
            reasons.append("PLRNN spectral error does not beat LDS")
        if periodic_ratio <= 0.1:
            reasons.append("PLRNN trajectory lacks a concentrated periodic spectrum")
        if plrnn.max_lyapunov is None or abs(plrnn.max_lyapunov) > 0.05:
            reasons.append("PLRNN maximal Lyapunov exponent is not near zero")
    else:
        occupancy = _leaf_occupancy(signal)
        if min(occupancy) < 0.05:
            reasons.append("PLRNN trajectory does not occupy both Lorenz leaf regions")
        if plrnn.max_lyapunov is None or plrnn.max_lyapunov <= 0:
            reasons.append("PLRNN maximal Lyapunov exponent is not positive")

    return BenchmarkCalibrationReport(
        system=system,
        status="PASS" if not reasons else "UNRESOLVED",
        reasons=tuple(reasons),
        plrnn_kl=plrnn_reference["kl_divergence"],
        lds_kl=lds_reference["kl_divergence"],
        plrnn_js=plrnn_reference["js_divergence"],
        lds_js=lds_reference["js_divergence"],
        plrnn_psd_log_rmse=plrnn_reference["psd_log_rmse"],
        lds_psd_log_rmse=lds_reference["psd_log_rmse"],
        max_lyapunov=plrnn.max_lyapunov,
        dominant_frequency=plrnn.dominant_frequency,
        periodic_power_ratio=periodic_ratio,
        leaf_occupancy=occupancy,
    )

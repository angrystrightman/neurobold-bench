"""Functional (non-causal) calibration workflow for fitted fMRI PLRNNs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel
from scipy.io import loadmat

from .artifacts import _unwrap_fit_struct, load_fit, save_run
from .config import BoldObservation
from .diagnostics import diagnose_run
from .simulation import simulate
from .workflows import generation_config_from_fit


class FMRICalibrationReport(BaseModel):
    status: Literal["PASS", "UNRESOLVED"]
    reasons: tuple[str, ...]
    training_stages: int
    parameters_finite: bool
    posterior_free_js: float
    nuisance_rms: float
    conditioned_motion: dict[str, Any]
    conditioned_zero_nuisance: dict[str, Any]
    autonomous: dict[str, Any]


def _marginal_js(reference: np.ndarray, generated: np.ndarray) -> float:
    left = np.asarray(reference, dtype=np.float64).reshape(-1, reference.shape[-1])
    right = np.asarray(generated, dtype=np.float64).reshape(-1, generated.shape[-1])
    center = left.mean(axis=0)
    scale = left.std(axis=0)
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    edges = np.arange(-4.0, 5.0, 1.0)
    left_counts = []
    right_counts = []
    for dimension in range(left.shape[1]):
        left_counts.append(np.histogram((left[:, dimension] - center[dimension]) / scale[dimension], edges)[0])
        right_counts.append(np.histogram((right[:, dimension] - center[dimension]) / scale[dimension], edges)[0])
    p = np.concatenate(left_counts).astype(float) + 1e-6
    q = np.concatenate(right_counts).astype(float) + 1e-6
    p /= p.sum()
    q /= q.sum()
    midpoint = 0.5 * (p + q)
    return float(
        0.5 * np.sum(p * np.log(p / midpoint))
        + 0.5 * np.sum(q * np.log(q / midpoint))
    )


def generate_fmri_calibration(
    fit_path: str | Path,
    output_dir: str | Path,
    *,
    autonomous_steps: int = 10_000,
    seed: int = 0,
    max_abs_state: float = 1e6,
) -> FMRICalibrationReport:
    """Generate motion, zero-nuisance, and autonomous runs from one fMRI fit."""

    fit_file = Path(fit_path)
    fitted = load_fit(fit_file)
    if not isinstance(fitted.observation, BoldObservation):
        raise ValueError("fMRI calibration requires a BOLD fit")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    conditioned_args = {
        "steps": fitted.simulation.steps,
        "seed": seed,
        "max_abs_state": max_abs_state,
    }
    motion_config = generation_config_from_fit(fit_file, **conditioned_args)
    zero_config = generation_config_from_fit(
        fit_file, **conditioned_args, zero_nuisance=True
    )
    autonomous_config = generation_config_from_fit(
        fit_file,
        steps=autonomous_steps,
        seed=seed,
        max_abs_state=max_abs_state,
        zero_inputs=True,
        zero_nuisance=True,
    )
    motion_result = simulate(motion_config)
    zero_result = simulate(zero_config)
    autonomous_result = simulate(autonomous_config)
    motion_dir = output / "conditioned-motion"
    zero_dir = output / "conditioned-zero-nuisance"
    autonomous_dir = output / "autonomous"
    save_run(motion_result, motion_config, motion_dir)
    save_run(zero_result, zero_config, zero_dir)
    save_run(autonomous_result, autonomous_config, autonomous_dir)

    payload = _unwrap_fit_struct(loadmat(fit_file, struct_as_record=False, squeeze_me=False))
    posterior = np.asarray(payload["posterior_state"], dtype=np.float64)
    required_parameters = ("mu0", "A", "W", "h", "C", "Sigma", "B", "Gamma", "J")
    parameters_finite = all(
        np.all(np.isfinite(np.asarray(payload[name], dtype=np.float64)))
        for name in required_parameters
    )
    training_stages = len(list(fit_file.parent.glob("stage-*.mat")))
    reasons: list[str] = []
    for label, result in (
        ("conditioned-motion", motion_result),
        ("conditioned-zero-nuisance", zero_result),
        ("autonomous", autonomous_result),
    ):
        if result.status != "completed":
            reasons.append(f"{label} generation stopped: {result.stop_reason}")
        elif float(np.max(np.var(result.signal, axis=(0, 1)))) <= 1e-10:
            reasons.append(f"{label} signal is degenerate")
    if training_stages != 5:
        reasons.append(f"expected 5 stage checkpoints, found {training_stages}")
    if not parameters_finite:
        reasons.append("fit contains non-finite parameters")

    shared_length = min(motion_result.signal.shape[1], zero_result.signal.shape[1])
    nuisance_rms = float(
        np.sqrt(
            np.mean(
                (
                    motion_result.signal[:, :shared_length]
                    - zero_result.signal[:, :shared_length]
                )
                ** 2
            )
        )
    )
    posterior_free_js = _marginal_js(posterior, autonomous_result.latent_state)
    return FMRICalibrationReport(
        status="PASS" if not reasons else "UNRESOLVED",
        reasons=tuple(reasons),
        training_stages=training_stages,
        parameters_finite=parameters_finite,
        posterior_free_js=posterior_free_js,
        nuisance_rms=nuisance_rms,
        conditioned_motion=diagnose_run(motion_dir).model_dump(mode="json"),
        conditioned_zero_nuisance=diagnose_run(zero_dir).model_dump(mode="json"),
        autonomous=diagnose_run(autonomous_dir).model_dump(mode="json"),
    )

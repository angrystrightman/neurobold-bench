"""Public forward-generation orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Mapping, TypedDict

import numpy as np

from .author_fit import ModelParameters, load_author_fit
from .config import AuthorFitRef, GeneratorConfig
from .dynamics import compute_model_metrics
from .hrf import build_hrf_prior, load_hrf_prior, sample_region_kernels
from .observation import apply_fir, observe_bold
from .simulation import simulate_latent


class GenerationResult(TypedDict):
    observed_signal: np.ndarray
    ground_truth: dict[str, Any]
    generation_config: dict[str, Any]


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    max_eigenvalue_real: float
    region_count: int


def _manual_model(config: GeneratorConfig) -> ModelParameters:
    dynamics = config.dynamics
    assert not isinstance(dynamics, AuthorFitRef)
    metrics = compute_model_metrics(dynamics.A, dynamics.process_covariance)
    digest = sha256()
    digest.update(np.ascontiguousarray(dynamics.A).tobytes())
    digest.update(np.ascontiguousarray(dynamics.process_covariance).tobytes())
    return ModelParameters(
        A=np.ascontiguousarray(dynamics.A),
        process_covariance=np.ascontiguousarray(dynamics.process_covariance),
        sigma2=None,
        stationary_covariance=metrics.stationary_covariance,
        dccov=metrics.dccov,
        entropy_production=metrics.entropy_production,
        source_sha256=digest.hexdigest(),
        source={"kind": "assumed_or_extended", "mode": "manual_parameters"},
    )


def _resolve_model(config: GeneratorConfig) -> ModelParameters:
    if isinstance(config.dynamics, AuthorFitRef):
        return load_author_fit(config.dynamics)
    return _manual_model(config)


def validate_config(config: GeneratorConfig | Mapping[str, Any]) -> ValidationReport:
    """Validate matrix semantics that require numerical linear algebra."""
    parsed = (
        config if isinstance(config, GeneratorConfig) else GeneratorConfig.model_validate(config)
    )
    errors: list[str] = []
    warnings: list[str] = []
    required_provenance = {
        "dynamics.parameters",
        "observation.hrf",
        "observation.noise",
        "simulation.time_grid",
        "simulation.initial_state",
        "simulation.seed",
    }
    missing_provenance = sorted(required_provenance - parsed.provenance.keys())
    if missing_provenance:
        errors.append(
            "missing provenance for critical parameter groups: "
            + ", ".join(missing_provenance)
        )
    try:
        model = _resolve_model(parsed)
        max_real = float(np.max(np.linalg.eigvals(model.A).real))
    except (ValueError, np.linalg.LinAlgError) as error:
        errors.append(str(error))
        if isinstance(parsed.dynamics, AuthorFitRef):
            return ValidationReport(False, tuple(errors), tuple(warnings), np.nan, 0)
        max_real = float(np.max(np.linalg.eigvals(parsed.dynamics.A).real))
        model = None
    if max_real >= 0.0 and not any("stable" in item for item in errors):
        errors.append("A must be strictly stable (all eigenvalue real parts below zero)")

    if model is not None:
        regions = model.A.shape[0]
    elif isinstance(parsed.dynamics, AuthorFitRef):
        regions = 0
    else:
        regions = parsed.dynamics.A.shape[0]
    covariance = parsed.observation.observation_covariance
    if covariance is not None:
        if covariance.shape != (regions, regions):
            errors.append("observation covariance must match model region count")
        elif not np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-12):
            errors.append("observation covariance must be symmetric")
        elif np.min(np.linalg.eigvalsh(covariance)) < -1e-12:
            errors.append("observation covariance must be positive semidefinite")
        elif isinstance(parsed.dynamics, AuthorFitRef) and not np.allclose(
            covariance,
            np.diag(np.diag(covariance)),
            rtol=0.0,
            atol=1e-12,
        ):
            errors.append("author/paper mode requires diagonal observation covariance")
    if parsed.observation.mode == "provided_fir":
        assert parsed.observation.kernels is not None
        if parsed.observation.kernels.shape[0] != regions:
            errors.append("FIR kernel region count must match dynamics")
        required = (parsed.observation.kernels.shape[1] - 1) * parsed.simulation.internal_dt_s
        if parsed.simulation.burn_in_s + 1e-12 < required:
            errors.append("burn_in_s must provide the full FIR prehistory")
    else:
        required = 17.0 * parsed.observation.kernel_dt_s
        if parsed.simulation.burn_in_s + 1e-12 < required:
            errors.append("paper HRF prior requires at least 17 taps of prehistory")
    return ValidationReport(
        valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        max_eigenvalue_real=max_real,
        region_count=regions,
    )


def generate_rsfmri(
    config: GeneratorConfig | Mapping[str, Any],
    innovations: Mapping[str, np.ndarray] | None = None,
) -> GenerationResult:
    """Generate latent OU activity and observed region-level BOLD."""
    parsed = (
        config if isinstance(config, GeneratorConfig) else GeneratorConfig.model_validate(config)
    )
    report = validate_config(parsed)
    if not report.valid:
        raise ValueError("invalid generator config: " + "; ".join(report.errors))
    model = _resolve_model(parsed)
    realized = innovations or {}
    root_seed_sequence = np.random.SeedSequence(parsed.simulation.seed)
    named_children = root_seed_sequence.spawn(4)
    latent = simulate_latent(
        model,
        parsed.simulation,
        initial_states=realized.get("initial_state"),
        process_innovations=realized.get("process_innovation"),
    )

    prior = None
    if parsed.observation.mode != "provided_fir":
        resource = parsed.observation.prior.resource if parsed.observation.prior else None
        if resource is None and np.isclose(parsed.observation.kernel_dt_s, 1.0):
            prior = load_hrf_prior("builtin:spm12-r7771-10000")
        elif resource is not None:
            prior = load_hrf_prior(resource)
        else:
            prior = build_hrf_prior(
                sample_count=10_000,
                seed=20240915,
                taps=18,
                sample_dt_s=parsed.observation.kernel_dt_s,
            )
    if "hrf_kernel" in realized:
        kernels = np.ascontiguousarray(np.asarray(realized["hrf_kernel"], dtype=np.float64))
    elif parsed.observation.mode == "provided_fir":
        assert parsed.observation.kernels is not None
        kernels = np.ascontiguousarray(parsed.observation.kernels)
    else:
        assert prior is not None
        if parsed.observation.mode == "paper_prior_mean":
            kernels = np.repeat(prior.mean[None, :], report.region_count, axis=0)
        else:
            hrf_child = named_children[2]
            hrf_seed = int(hrf_child.generate_state(1, dtype=np.uint64)[0])
            kernels = sample_region_kernels(prior, regions=report.region_count, seed=hrf_seed)

    ratio = int(round(parsed.simulation.tr_s / parsed.simulation.internal_dt_s))
    fir = apply_fir(
        latent.latent_state_full,
        kernels,
        burn_in_steps=latent.burn_in_steps,
        tr_ratio=ratio,
        internal_dt_s=parsed.simulation.internal_dt_s,
    )
    observed = observe_bold(
        fir.bold_noiseless,
        observation_covariance=parsed.observation.observation_covariance,
        target_snr=parsed.observation.target_snr,
        seed=parsed.simulation.seed,
        observation_noise=realized.get("observation_noise"),
    )
    covariance = model.stationary_covariance
    reversibility_residual = float(
        np.linalg.norm(model.A @ covariance - covariance @ model.A.T)
        / max(np.linalg.norm(model.A @ covariance), 1e-15)
    )
    truth: dict[str, Any] = {
        "A": model.A,
        "process_covariance": model.process_covariance,
        "transition_matrix": latent.transition_matrix,
        "discrete_process_covariance": latent.discrete_process_covariance,
        "stationary_covariance": covariance,
        "dccov": model.dccov,
        "entropy_production": model.entropy_production,
        "node_irreversibility": np.sum(np.abs(model.dccov), axis=1),
        "node_flow": np.sum(model.dccov, axis=0),
        "reversibility_residual": reversibility_residual,
        "stability_eigenvalues": np.linalg.eigvals(model.A),
        "latent_state_full": latent.latent_state_full,
        "latent_state": latent.latent_state,
        "initial_state": latent.initial_state,
        "process_innovation": latent.process_innovation,
        "bold_noiseless": fir.bold_noiseless,
        "observation_noise": observed.observation_noise,
        "observation_covariance": observed.observation_covariance,
        "hrf_kernel": kernels,
        "time_internal_s": latent.time_analysis_s,
        "time_internal_full_s": latent.time_full_s,
        "time_bold_s": fir.time_bold_s,
        "sampled_internal_indices": fir.sampled_internal_indices,
        "model_source": model.source,
        "model_source_sha256": model.source_sha256,
        "seed_map": {
            **latent.seed_map,
            **observed.seed_map,
            "hrf_spawn_key": list(named_children[2].spawn_key),
        },
    }
    if prior is not None:
        truth.update(
            {
                "hrf_prior_mean": prior.mean,
                "hrf_prior_covariance": prior.covariance,
                "hrf_prior_pca_basis": prior.pca_basis,
                "hrf_prior_pca_variance": prior.pca_variance,
                "hrf_prior_provenance": prior.provenance,
            }
        )
    if model.author_stationary_covariance is not None:
        truth.update(
            {
                "author_stationary_covariance": model.author_stationary_covariance,
                "author_dccov": model.author_dccov,
                "author_entropy_production": model.author_entropy_production,
                "author_stationary_covariance_residual": model.stationary_covariance_residual,
                "author_dccov_residual": model.dccov_residual,
                "author_entropy_residual": model.entropy_residual,
            }
        )
    return {
        "observed_signal": observed.observed_signal,
        "ground_truth": truth,
        "generation_config": parsed.model_dump(mode="json"),
    }

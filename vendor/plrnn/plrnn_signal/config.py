"""Validated configuration models for PLRNN signal generation."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)


def _as_float_array(value: object) -> np.ndarray:
    # Canonical C layout is part of numerical reproducibility.  SciPy loads
    # MATLAB matrices in Fortran order, while JSON replay reconstructs them in
    # C order; BLAS may then accumulate dot products in a different order and
    # diverge by a few ulps over long trajectories.
    return np.ascontiguousarray(value, dtype=np.float64)


FloatArray = Annotated[
    np.ndarray,
    BeforeValidator(_as_float_array),
    PlainSerializer(lambda value: value.tolist(), return_type=list, when_used="json"),
]


def _require_finite(name: str, value: np.ndarray) -> None:
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain only finite values")


def _require_vector(name: str, value: np.ndarray, size: int | None = None) -> None:
    if value.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    if size is not None and value.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")
    _require_finite(name, value)


def _require_matrix(
    name: str,
    value: np.ndarray,
    shape: tuple[int, int] | None = None,
) -> None:
    if value.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    _require_finite(name, value)


def _require_covariance(name: str, value: np.ndarray, *, diagonal: bool) -> None:
    _require_matrix(name, value)
    if value.shape[0] != value.shape[1]:
        raise ValueError(f"{name} must be square")
    if not np.allclose(value, value.T, rtol=0.0, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    if np.min(np.linalg.eigvalsh(value)) < -1e-12:
        raise ValueError(f"{name} must be positive semidefinite")
    if diagonal and not np.allclose(value, np.diag(np.diag(value)), rtol=0.0, atol=1e-12):
        raise ValueError(f"{name} must preserve the paper's diagonal noise assumption")


class ArrayModel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)


class PLRNNDynamics(ArrayModel):
    """Parameters of z[t] = A z[t-1] + W relu(z[t-1]) + h + C s[t] + eps."""

    kind: Literal["plrnn"] = "plrnn"
    mu0: FloatArray
    A: FloatArray
    W: FloatArray
    h: FloatArray
    C: FloatArray
    Sigma: FloatArray
    activation: Literal["relu", "identity"] = "relu"

    @model_validator(mode="after")
    def validate_dynamics(self) -> "PLRNNDynamics":
        _require_vector("mu0", self.mu0)
        latent_dim = self.mu0.size
        _require_vector("h", self.h, latent_dim)
        for name in ("A", "W", "Sigma"):
            _require_matrix(name, getattr(self, name), (latent_dim, latent_dim))
        _require_matrix("C", self.C)
        if self.C.shape[0] != latent_dim:
            raise ValueError(f"C must have {latent_dim} rows")
        if not np.allclose(self.A, np.diag(np.diag(self.A)), rtol=0.0, atol=1e-12):
            raise ValueError("A must be diagonal")
        if not np.allclose(np.diag(self.W), 0.0, rtol=0.0, atol=1e-12):
            raise ValueError("W diagonal must be zero")
        _require_covariance("Sigma", self.Sigma, diagonal=True)
        return self


class LorenzDynamics(ArrayModel):
    """Parameters of the three-dimensional Lorenz flow."""

    kind: Literal["lorenz"] = "lorenz"
    initial_state: FloatArray
    sigma: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    rho: float = Field(default=28.0, gt=0, allow_inf_nan=False)
    beta: float = Field(default=8.0 / 3.0, gt=0, allow_inf_nan=False)
    process_covariance: FloatArray

    @model_validator(mode="after")
    def validate_dynamics(self) -> "LorenzDynamics":
        _require_vector("initial_state", self.initial_state, 3)
        _require_covariance("process_covariance", self.process_covariance, diagonal=True)
        if self.process_covariance.shape != (3, 3):
            raise ValueError("process_covariance must have shape (3, 3)")
        return self


class VanDerPolDynamics(ArrayModel):
    """Parameters of the two-dimensional van der Pol flow."""

    kind: Literal["van_der_pol"] = "van_der_pol"
    initial_state: FloatArray
    mu: float = Field(default=2.0, ge=0, allow_inf_nan=False)
    omega: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    process_covariance: FloatArray

    @model_validator(mode="after")
    def validate_dynamics(self) -> "VanDerPolDynamics":
        _require_vector("initial_state", self.initial_state, 2)
        _require_covariance("process_covariance", self.process_covariance, diagonal=True)
        if self.process_covariance.shape != (2, 2):
            raise ValueError("process_covariance must have shape (2, 2)")
        return self


Dynamics = Annotated[
    PLRNNDynamics | LorenzDynamics | VanDerPolDynamics,
    Field(discriminator="kind"),
]


class SimulationSpec(ArrayModel):
    steps: int = Field(gt=0)
    burn_in: int = Field(default=0, ge=0)
    trials: int = Field(default=1, gt=0)
    seed: int = Field(default=0, ge=0)
    inputs: FloatArray | None = None
    max_abs_state: float = Field(default=1e6, gt=0, allow_inf_nan=False)
    dt: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    substeps: int = Field(default=1, gt=0)

    @model_validator(mode="after")
    def validate_inputs(self) -> "SimulationSpec":
        if self.inputs is None:
            return self
        if self.inputs.ndim not in (2, 3):
            raise ValueError("inputs must have shape (time, input) or (trial, time, input)")
        _require_finite("inputs", self.inputs)
        return self


class DirectObservation(ArrayModel):
    kind: Literal["direct"] = "direct"
    B: FloatArray
    Gamma: FloatArray
    state_transform: Literal["relu", "identity"] = "relu"

    @model_validator(mode="after")
    def validate_observation(self) -> "DirectObservation":
        _require_matrix("B", self.B)
        _require_covariance("Gamma", self.Gamma, diagonal=True)
        if self.Gamma.shape != (self.B.shape[0], self.B.shape[0]):
            raise ValueError("Gamma dimensions must match B observation rows")
        return self


class BoldObservation(ArrayModel):
    kind: Literal["bold"] = "bold"
    B: FloatArray
    Gamma: FloatArray
    tr: float = Field(gt=0)
    hrf_params: FloatArray = Field(
        default_factory=lambda: np.array([6.0, 16.0, 1.0, 1.0, 6.0, 0.0, 32.0])
    )
    J: FloatArray
    nuisance: FloatArray

    @model_validator(mode="after")
    def validate_observation(self) -> "BoldObservation":
        _require_matrix("B", self.B)
        _require_covariance("Gamma", self.Gamma, diagonal=True)
        if self.Gamma.shape != (self.B.shape[0], self.B.shape[0]):
            raise ValueError("Gamma dimensions must match B observation rows")
        _require_vector("hrf_params", self.hrf_params, 7)
        if np.any(self.hrf_params[[0, 1, 2, 3, 4, 6]] <= 0):
            raise ValueError("hrf_params delays, dispersions, ratio, and length must be positive")
        _require_matrix("J", self.J)
        if self.J.shape[0] != self.B.shape[0]:
            raise ValueError("J observation rows must match B")
        if self.nuisance.ndim not in (2, 3):
            raise ValueError(
                "nuisance must have shape (time, covariate) or "
                "(trial, time, covariate)"
            )
        _require_finite("nuisance", self.nuisance)
        if self.nuisance.shape[-1] != self.J.shape[1]:
            raise ValueError("nuisance feature axis must match J columns")
        return self


Observation = Annotated[
    DirectObservation | BoldObservation,
    Field(discriminator="kind"),
]


class GeneratorConfig(ArrayModel):
    schema_version: Literal["1.0", "1.1"] = "1.1"
    dynamics: Dynamics
    simulation: SimulationSpec
    observation: Observation | None = None

    @model_validator(mode="before")
    @classmethod
    def inject_legacy_dynamics_kind(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        dynamics = value.get("dynamics")
        if isinstance(dynamics, dict) and "kind" not in dynamics:
            value = dict(value)
            value["dynamics"] = {"kind": "plrnn", **dynamics}
        return value

    @model_validator(mode="after")
    def validate_cross_component_shapes(self) -> "GeneratorConfig":
        if isinstance(self.dynamics, PLRNNDynamics):
            latent_dim, input_dim = self.dynamics.C.shape
            if self.simulation.dt is not None:
                raise ValueError("dt is only valid for continuous-time dynamics")
            if self.simulation.substeps != 1:
                raise ValueError("substeps is only valid for continuous-time dynamics")
        else:
            latent_dim = self.dynamics.initial_state.size
            input_dim = 0
            if self.schema_version == "1.0":
                raise ValueError("schema 1.0 supports only PLRNN dynamics")
            if self.simulation.dt is None:
                raise ValueError("dt is required for continuous-time dynamics")
            if self.simulation.inputs is not None:
                raise ValueError("inputs are not supported for continuous-time dynamics")
            if isinstance(self.observation, BoldObservation):
                raise ValueError("BOLD observation is not supported for continuous-time dynamics")
            if (
                isinstance(self.observation, DirectObservation)
                and self.observation.state_transform != "identity"
            ):
                raise ValueError(
                    "continuous-time dynamics require identity direct observation"
                )
        if self.schema_version == "1.0" and self.observation is None:
            raise ValueError("schema 1.0 requires an observation")
        if self.observation is not None and self.observation.B.shape[1] != latent_dim:
            raise ValueError("B latent dimension must match dynamics")
        if isinstance(self.observation, BoldObservation):
            required_time = self.simulation.burn_in + self.simulation.steps
            nuisance = self.observation.nuisance
            if nuisance.shape[-2] != required_time:
                raise ValueError(
                    f"nuisance time axis must equal burn_in + steps ({required_time})"
                )
            if nuisance.ndim == 3 and nuisance.shape[0] != self.simulation.trials:
                raise ValueError("nuisance trial axis must match simulation trials")
        inputs = self.simulation.inputs
        if inputs is None:
            return self
        if inputs.shape[-1] != input_dim:
            raise ValueError("inputs feature axis must match C columns")
        required_time = self.simulation.burn_in + self.simulation.steps
        if inputs.shape[-2] != required_time:
            raise ValueError(
                f"inputs time axis must equal burn_in + steps ({required_time})"
            )
        if inputs.ndim == 3 and inputs.shape[0] != self.simulation.trials:
            raise ValueError("inputs trial axis must match simulation trials")
        return self


class ValidationReport(BaseModel):
    is_valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def load_config(path: str | Path) -> GeneratorConfig:
    """Load and validate a YAML generator configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("configuration root must be a mapping")
    if "fit_artifact" in payload:
        from .artifacts import load_fit

        fit_path = Path(payload["fit_artifact"])
        if not fit_path.is_absolute():
            fit_path = config_path.parent / fit_path
        merged = load_fit(fit_path).model_dump(mode="json")

        def deep_update(base: dict, updates: dict) -> None:
            for key, value in updates.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    deep_update(base[key], value)
                else:
                    base[key] = value

        overrides = {key: value for key, value in payload.items() if key != "fit_artifact"}
        if "dynamics" in overrides:
            raise ValueError("fit-referenced configs may not override fitted dynamics")
        deep_update(merged, overrides)
        payload = merged
    return GeneratorConfig.model_validate(payload)


def validate_config(config: GeneratorConfig) -> ValidationReport:
    """Return non-mutating dynamical warnings for an already valid config."""

    warnings: list[str] = []
    if isinstance(config.dynamics, PLRNNDynamics) and np.any(
        np.abs(np.diag(config.dynamics.A)) >= 1.0
    ):
        warnings.append(
            "A contains a unit-or-larger diagonal coefficient; some activation "
            "regions may be unstable. Parameters were not modified."
        )
    return ValidationReport(is_valid=True, warnings=tuple(warnings))

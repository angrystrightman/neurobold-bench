"""Strict configuration models and YAML loading."""

from __future__ import annotations

from pathlib import Path
from hashlib import sha256
from typing import Annotated, Literal, TypeAlias

import numpy as np
import yaml
import h5py
from scipy.io import loadmat
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    PositiveFloat,
    PositiveInt,
    model_validator,
)


def _as_finite_array(value: object) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
    if array.ndim == 0 or not np.isfinite(array).all():
        raise ValueError("numeric arrays must be non-scalar and finite")
    return array


NumericArray: TypeAlias = Annotated[
    np.ndarray,
    BeforeValidator(_as_finite_array),
    PlainSerializer(lambda value: value.tolist(), return_type=list),
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


class ParameterProvenance(StrictModel):
    status: Literal[
        "paper_specified",
        "author_artifact",
        "paper_informed_reconstruction",
        "assumed_or_extended",
    ]
    source_tier: str = Field(min_length=1)
    source_locator: str = Field(min_length=1)
    note: str


class ArrayRef(StrictModel):
    """Reference a numeric NPY/NPZ/MAT/HDF5 array with optional hash pinning."""

    path: str = Field(min_length=1)
    key: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class AuthorFitRef(StrictModel):
    kind: Literal["author_fit"] = "author_fit"
    dataset: Literal["mouse", "mpi_lmbb", "hcp"]
    subject_index: int = Field(ge=0)
    variant: Literal[
        "original_fit", "time_reversed_data_fit", "symmetric_fit"
    ] = "original_fit"
    mat_path: str | None = None

    @model_validator(mode="after")
    def validate_released_variant(self) -> "AuthorFitRef":
        if self.dataset != "mouse" and self.variant != "original_fit":
            raise ValueError("human datasets release only original_fit")
        return self


class ContinuousLinearDynamics(StrictModel):
    kind: Literal["continuous_linear"] = "continuous_linear"
    A: NumericArray
    process_covariance: NumericArray

    @model_validator(mode="after")
    def validate_shapes(self) -> "ContinuousLinearDynamics":
        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
            raise ValueError("A must be a square matrix")
        if self.process_covariance.shape != self.A.shape:
            raise ValueError("process_covariance must match A")
        return self


class HRFPriorRef(StrictModel):
    resource: str | None = None


class FIRObservation(StrictModel):
    mode: Literal["provided_fir", "paper_prior_mean", "paper_prior_sampled"]
    kernels: NumericArray | None = None
    prior: HRFPriorRef | None = None
    kernel_dt_s: PositiveFloat
    observation_covariance: NumericArray | None = None
    target_snr: PositiveFloat | None = None

    @model_validator(mode="after")
    def validate_observation(self) -> "FIRObservation":
        noise_count = int(self.observation_covariance is not None) + int(
            self.target_snr is not None
        )
        if noise_count != 1:
            raise ValueError(
                "exactly one of observation_covariance and target_snr is required"
            )
        if self.mode == "provided_fir" and self.kernels is None:
            raise ValueError("provided_fir requires kernels")
        if self.mode != "provided_fir" and self.kernels is not None:
            raise ValueError("paper-prior modes do not accept explicit kernels")
        if self.kernels is not None and self.kernels.ndim != 2:
            raise ValueError("kernels must have shape (region, lag)")
        return self


class SimulationSpec(StrictModel):
    duration_s: PositiveFloat
    internal_dt_s: PositiveFloat
    tr_s: PositiveFloat
    trials: PositiveInt = 1
    burn_in_s: float = Field(default=0.0, ge=0.0)
    initial_state: Literal["stationary"] | list[float] = "stationary"
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    max_abs_state: PositiveFloat = 1e6


class GeneratorConfig(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    dynamics: AuthorFitRef | ContinuousLinearDynamics
    observation: FIRObservation
    simulation: SimulationSpec
    provenance: dict[str, ParameterProvenance]

    @model_validator(mode="after")
    def validate_components(self) -> "GeneratorConfig":
        ratio = self.simulation.tr_s / self.simulation.internal_dt_s
        if not np.isclose(ratio, round(ratio), rtol=0.0, atol=1e-12):
            raise ValueError("tr_s must be an integer multiple of internal_dt_s")
        if not np.isclose(
            self.observation.kernel_dt_s,
            self.simulation.internal_dt_s,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("kernel_dt_s must equal internal_dt_s")
        duration_ratio = self.simulation.duration_s / self.simulation.tr_s
        if not np.isclose(
            duration_ratio, round(duration_ratio), rtol=0.0, atol=1e-12
        ):
            raise ValueError("duration_s must be an integer multiple of tr_s")
        if isinstance(self.dynamics, ContinuousLinearDynamics):
            n_regions = self.dynamics.A.shape[0]
            if (
                self.observation.kernels is not None
                and self.observation.kernels.shape[0] != n_regions
            ):
                raise ValueError("kernel region count must match A")
            if (
                self.observation.observation_covariance is not None
                and self.observation.observation_covariance.shape
                != (n_regions, n_regions)
            ):
                raise ValueError("observation_covariance must match A")
            if isinstance(self.simulation.initial_state, list) and len(
                self.simulation.initial_state
            ) != n_regions:
                raise ValueError("initial_state length must match A")
        return self


def load_config(path: str | Path) -> GeneratorConfig:
    """Load a strict YAML configuration."""
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    for parent, field in (
        (raw.get("dynamics", {}), "A"),
        (raw.get("dynamics", {}), "process_covariance"),
        (raw.get("observation", {}), "kernels"),
        (raw.get("observation", {}), "observation_covariance"),
    ):
        value = parent.get(field)
        if isinstance(value, dict) and "path" in value:
            parent[field] = _load_array_reference(
                ArrayRef.model_validate(value), config_path.parent
            ).tolist()
    return GeneratorConfig.model_validate(raw)


def _load_array_reference(reference: ArrayRef, base_dir: Path) -> np.ndarray:
    path = Path(reference.path)
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"array reference does not exist: {path}")
    digest = sha256(path.read_bytes()).hexdigest()
    if reference.sha256 is not None and digest != reference.sha256:
        raise ValueError(
            f"array reference SHA-256 mismatch: expected {reference.sha256}, got {digest}"
        )
    suffix = path.suffix.lower()
    if suffix == ".npy":
        if reference.key is not None:
            raise ValueError("NPY array references do not use key")
        value = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            key = reference.key
            if key is None:
                if len(archive.files) != 1:
                    raise ValueError("NPZ array reference requires key when multiple arrays exist")
                key = archive.files[0]
            value = archive[key]
    elif suffix == ".mat":
        if reference.key is None:
            raise ValueError("MAT array reference requires key")
        value = loadmat(path, squeeze_me=True)[reference.key]
    elif suffix in {".h5", ".hdf5"}:
        if reference.key is None:
            raise ValueError("HDF5 array reference requires key")
        with h5py.File(path, "r") as handle:
            value = handle[reference.key][...]
    else:
        raise ValueError(f"unsupported array reference format: {suffix}")
    return _as_finite_array(value)

"""Immutable run artifacts, MAT bridging, and exact replay."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pydantic
import scipy
from scipy.io import loadmat, savemat

from .config import (
    BoldObservation,
    DirectObservation,
    GeneratorConfig,
    LorenzDynamics,
    PLRNNDynamics,
    SimulationSpec,
    VanDerPolDynamics,
)
from .simulation import SimulationResult, simulate


ARTIFACT_SCHEMA_VERSION = "1.1"


@dataclass(frozen=True, slots=True)
class RunArtifact:
    path: Path
    arrays_path: Path
    manifest_path: Path
    mat_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ReplayReport:
    exact: bool
    mismatches: tuple[str, ...]
    checked_arrays: tuple[str, ...]


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(_canonical_json(list(array.shape)))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _git_state(path: Path) -> dict[str, Any]:
    try:
        root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unavailable", "dirty": None}


def _axis_order(name: str, value: np.ndarray) -> list[str]:
    if name == "hrf":
        return ["hrf_time"]
    if name == "time":
        return ["time"]
    if value.ndim == 3:
        return ["trial", "time", "dimension"]
    return [f"axis_{index}" for index in range(value.ndim)]


def _effective_config_payload(config: GeneratorConfig) -> dict[str, Any]:
    payload = config.model_dump(mode="json")
    payload["schema_version"] = "1.1"
    return payload


def _manifest(result: SimulationResult, config: GeneratorConfig, base: Path) -> dict[str, Any]:
    config_payload = _effective_config_payload(config)
    arrays = result.arrays()
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "axis_order": list(result.axis_order),
        "config": config_payload,
        "config_sha256": hashlib.sha256(_canonical_json(config_payload)).hexdigest(),
        "arrays": {
            name: {
                "sha256": _array_sha256(value),
                "shape": list(value.shape),
                "dtype": value.dtype.str,
                "axis_order": _axis_order(name, value),
            }
            for name, value in arrays.items()
        },
        "rng": {
            "algorithm": "PCG64",
            "seed": config.simulation.seed,
            "streams": 2,
        },
        "run_status": {
            "status": result.status,
            "stop_reason": result.stop_reason,
            "failed_step": result.failed_step,
            "completed_steps": int(result.latent_state.shape[1]),
            "planned_steps": int(
                config.simulation.burn_in + config.simulation.steps
            ),
        },
        "runtime": {
            "started_at_utc": result.started_at_utc,
            "duration_seconds": result.duration_seconds,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "host": platform.node(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pydantic": pydantic.__version__,
            "image_digest": os.environ.get("PLRNN_IMAGE_DIGEST", "unavailable"),
        },
        "git": _git_state(base),
    }


def save_run(
    result: SimulationResult,
    config: GeneratorConfig,
    output_dir: str | Path,
    *,
    export_mat: bool = False,
) -> RunArtifact:
    """Create an immutable run directory; an existing target is never touched."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    arrays_path = destination / "arrays.npz"
    manifest_path = destination / "manifest.json"
    mat_path = destination / "arrays.mat" if export_mat else None

    arrays = result.arrays()
    np.savez_compressed(arrays_path, **arrays)
    manifest = _manifest(result, config, destination)
    manifest_path.write_bytes(_canonical_json(manifest) + b"\n")
    if mat_path is not None:
        mat_payload: dict[str, Any] = dict(arrays)
        dynamics = config.dynamics
        mat_payload["dynamics_kind"] = dynamics.kind
        if isinstance(dynamics, PLRNNDynamics):
            mat_payload.update(
                {
                    "mu0": dynamics.mu0,
                    "A": dynamics.A,
                    "W": dynamics.W,
                    "h": dynamics.h,
                    "C": dynamics.C,
                    "Sigma": dynamics.Sigma,
                    "activation": dynamics.activation,
                }
            )
        else:
            mat_payload.update(
                {
                    "initial_state": dynamics.initial_state,
                    "process_covariance": dynamics.process_covariance,
                    "dt": config.simulation.dt,
                    "substeps": config.simulation.substeps,
                }
            )
            if isinstance(dynamics, LorenzDynamics):
                mat_payload.update(
                    {
                        "sigma": dynamics.sigma,
                        "rho": dynamics.rho,
                        "beta": dynamics.beta,
                    }
                )
            elif isinstance(dynamics, VanDerPolDynamics):
                mat_payload.update({"mu": dynamics.mu, "omega": dynamics.omega})
        if config.observation is not None:
            mat_payload.update(
                {"B": config.observation.B, "Gamma": config.observation.Gamma}
            )
        if isinstance(config.observation, BoldObservation):
            mat_payload.update(
                {
                    "J": config.observation.J,
                    "TR": config.observation.tr,
                    "hrf_params": config.observation.hrf_params,
                    "nuisance": config.observation.nuisance,
                }
            )
        mat_payload["axis_order"] = "trial,time,dimension"
        mat_payload["artifact_schema_version"] = ARTIFACT_SCHEMA_VERSION
        mat_payload["config_json"] = _canonical_json(
            _effective_config_payload(config)
        ).decode("utf-8")
        savemat(mat_path, mat_payload, do_compression=True, oned_as="row")
    return RunArtifact(destination, arrays_path, manifest_path, mat_path)


def replay_run(run_dir: str | Path) -> ReplayReport:
    """Verify stored hashes, then regenerate from persisted innovations."""

    directory = Path(run_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    mismatches: list[str] = []
    if manifest.get("artifact_schema_version") not in {"1.0", "1.1"}:
        mismatches.append("artifact_schema_version:unsupported")
    actual_config_hash = hashlib.sha256(_canonical_json(manifest["config"])).hexdigest()
    if actual_config_hash != manifest.get("config_sha256"):
        mismatches.append("config:stored_hash")
    config = GeneratorConfig.model_validate(manifest["config"])
    with np.load(directory / "arrays.npz", allow_pickle=False) as archive:
        stored = {name: archive[name] for name in archive.files}

    for name, metadata in manifest["arrays"].items():
        if name not in stored or _array_sha256(stored[name]) != metadata["sha256"]:
            mismatches.append(f"{name}:stored_hash")

    required = {"process"}
    if config.observation is not None:
        required.add("observation")
    innovation_arrays = {
        "process": stored.get("process_noise"),
        "observation": stored.get("observation_noise"),
    }
    if any(innovation_arrays[name] is None for name in required):
        mismatches.append("innovations:missing")
        return ReplayReport(False, tuple(mismatches), tuple(sorted(stored)))

    replayed = simulate(config, innovations=innovation_arrays)
    replayed_arrays = replayed.arrays()
    for name, value in stored.items():
        if name not in replayed_arrays or not np.array_equal(value, replayed_arrays[name]):
            mismatches.append(f"{name}:replay_value")
    return ReplayReport(not mismatches, tuple(mismatches), tuple(sorted(stored)))


def _required_mat_array(payload: dict[str, Any], name: str) -> np.ndarray:
    if name not in payload:
        raise ValueError(f"fit artifact is missing required field {name}")
    return np.asarray(payload[name], dtype=np.float64)


def _unwrap_fit_struct(payload: dict[str, Any]) -> dict[str, Any]:
    if "fit" not in payload:
        return payload
    candidate = np.asarray(payload["fit"], dtype=object)
    if candidate.size != 1:
        raise ValueError("fit must be a scalar MATLAB struct")
    struct = candidate.reshape(-1)[0]
    field_names = getattr(struct, "_fieldnames", None)
    if not field_names:
        raise ValueError("fit must be a MATLAB struct with numeric fields")
    return {name: getattr(struct, name) for name in field_names}


def _mat_string(value: Any, default: str) -> str:
    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    if array.dtype.kind in ("U", "S"):
        return "".join(str(item) for item in array.reshape(-1)).strip()
    return str(array.reshape(-1)[0]).strip()


def load_fit(path: str | Path) -> GeneratorConfig:
    """Load the plain numeric MAT schema exported by the Octave bridge."""

    payload = _unwrap_fit_struct(
        loadmat(Path(path), struct_as_record=False, squeeze_me=False)
    )
    mu0 = _required_mat_array(payload, "mu0").reshape(-1)
    h = _required_mat_array(payload, "h").reshape(-1)
    C = _required_mat_array(payload, "C")
    if C.size == 0:
        C = np.zeros((mu0.size, 0), dtype=np.float64)
    model_kind = _mat_string(payload.get("model_kind"), "plrnn").lower()
    activation = "identity" if model_kind == "lds" else "relu"
    dynamics = PLRNNDynamics(
        mu0=mu0,
        A=_required_mat_array(payload, "A"),
        W=_required_mat_array(payload, "W"),
        h=h,
        C=C,
        Sigma=_required_mat_array(payload, "Sigma"),
        activation=activation,
    )
    posterior = payload.get("posterior_state")
    if posterior is not None and np.asarray(posterior).ndim >= 2:
        steps = int(np.asarray(posterior).shape[-2])
    elif "steps" in payload:
        steps = int(np.asarray(payload["steps"]).reshape(-1)[0])
    else:
        raise ValueError("fit artifact must contain posterior_state or steps")
    inputs = np.asarray(
        payload.get("inputs", np.zeros((steps, dynamics.C.shape[1]))),
        dtype=np.float64,
    )
    simulation = SimulationSpec(steps=steps, inputs=inputs)
    if "J" in payload and "TR" in payload:
        nuisance = np.asarray(
            payload.get("nuisance", np.zeros((steps, _required_mat_array(payload, "J").shape[1]))),
            dtype=np.float64,
        )
        observation = BoldObservation(
            B=_required_mat_array(payload, "B"),
            Gamma=_required_mat_array(payload, "Gamma"),
            tr=float(_required_mat_array(payload, "TR").reshape(-1)[0]),
            hrf_params=np.asarray(
                payload.get("hrf_params", [6.0, 16.0, 1.0, 1.0, 6.0, 0.0, 32.0])
            ).reshape(-1),
            J=_required_mat_array(payload, "J"),
            nuisance=nuisance,
        )
    else:
        observation = DirectObservation(
            B=_required_mat_array(payload, "B"),
            Gamma=_required_mat_array(payload, "Gamma"),
            state_transform=activation,
        )
    return GeneratorConfig(
        dynamics=dynamics,
        simulation=simulation,
        observation=observation,
    )

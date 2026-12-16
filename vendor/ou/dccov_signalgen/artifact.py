"""Immutable, hashed HDF5 artifacts and exact stochastic replay."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from typing import Any, Mapping

import h5py
import numpy as np

from .config import GeneratorConfig
from .generator import GenerationResult, generate_rsfmri


class ArtifactError(RuntimeError):
    pass


MINIMUM_FREE_BYTES = 6 * 1024**3


@dataclass(frozen=True)
class RunArtifact:
    run_dir: Path
    manifest_path: Path
    data_path: Path
    config_sha256: str


@dataclass(frozen=True)
class VerificationReport:
    valid: bool
    errors: tuple[str, ...]
    checked_datasets: int


@dataclass(frozen=True)
class ReplayReport:
    exact: bool
    mismatched_arrays: tuple[str, ...]
    checked_arrays: int


_ARRAY_METADATA: dict[str, tuple[list[str], str]] = {
    "observed_signal": (["trial", "bold_time", "region"], "percent_BOLD"),
    "latent_state_full": (["trial", "internal_time_full", "region"], "arbitrary_neural_unit"),
    "latent_state": (["trial", "internal_time", "region"], "arbitrary_neural_unit"),
    "initial_state": (["trial", "region"], "arbitrary_neural_unit"),
    "process_innovation": (["trial", "transition", "region"], "arbitrary_neural_unit"),
    "bold_noiseless": (["trial", "bold_time", "region"], "percent_BOLD"),
    "observation_noise": (["trial", "bold_time", "region"], "percent_BOLD"),
    "hrf_kernel": (["region", "lag"], "percent_BOLD_per_neural_unit"),
    "time_internal_s": (["internal_time"], "s"),
    "time_internal_full_s": (["internal_time_full"], "s"),
    "time_bold_s": (["bold_time"], "s"),
    "A": (["post_region", "pre_region"], "s^-1"),
    "process_covariance": (["region", "region"], "neural_unit^2/s"),
    "transition_matrix": (["post_region", "pre_region"], "1"),
    "discrete_process_covariance": (["region", "region"], "neural_unit^2"),
    "stationary_covariance": (["region", "region"], "neural_unit^2"),
    "dccov": (["region", "region"], "neural_unit^2/s"),
    "node_irreversibility": (["region"], "neural_unit^2/s"),
    "node_flow": (["region"], "neural_unit^2/s"),
    "stability_eigenvalues": (["mode"], "s^-1"),
    "sampled_internal_indices": (["bold_time"], "internal_sample_index"),
    "hrf_prior_mean": (["lag"], "percent_BOLD_per_neural_unit"),
    "hrf_prior_covariance": (["lag", "lag"], "percent_BOLD^2_per_neural_unit^2"),
    "hrf_prior_pca_basis": (["lag", "component"], "1"),
    "hrf_prior_pca_variance": (["component"], "percent_BOLD^2_per_neural_unit^2"),
    "author_stationary_covariance": (["region", "region"], "neural_unit^2"),
    "author_dccov": (["region", "region"], "neural_unit^2/s"),
    "observation_covariance": (["region", "region"], "percent_BOLD^2"),
}


def _jsonify(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    return value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        _jsonify(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = sha256()
    digest.update(str(contiguous.dtype).encode())
    digest.update(_canonical_json(list(contiguous.shape)))
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _axes_for(name: str, ndim: int) -> tuple[list[str], str]:
    axes, unit = _ARRAY_METADATA.get(name, ([f"axis_{index}" for index in range(ndim)], "1"))
    if len(axes) != ndim:
        axes = [f"axis_{index}" for index in range(ndim)]
    return axes, unit


def save_generation(
    result: GenerationResult,
    config: GeneratorConfig | Mapping[str, Any],
    output_dir: str | Path,
) -> RunArtifact:
    """Write a complete run without ever overwriting an existing directory."""
    parsed = (
        config
        if isinstance(config, GeneratorConfig)
        else GeneratorConfig.model_validate(config)
    )
    output = Path(output_dir).resolve()
    if output.exists():
        raise ArtifactError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(output.parent).free
    if free_bytes < MINIMUM_FREE_BYTES:
        raise ArtifactError(
            f"free disk below 6 GiB safety threshold: {free_bytes} bytes"
        )
    save_started = datetime.now(timezone.utc)
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        data_path = temp / "data.h5"
        datasets: dict[str, dict[str, Any]] = {}
        ground_metadata: dict[str, Any] = {}
        with h5py.File(data_path, "w") as handle:
            arrays: list[tuple[str, np.ndarray, str]] = [
                ("observed_signal", np.asarray(result["observed_signal"]), "observed_signal")
            ]
            for key, value in result["ground_truth"].items():
                if isinstance(value, np.ndarray):
                    arrays.append((f"ground_truth/{key}", value, key))
                else:
                    ground_metadata[key] = _jsonify(value)
            for path, array, semantic_name in arrays:
                kwargs: dict[str, Any] = {}
                if array.ndim > 0 and array.size > 0:
                    kwargs = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
                handle.create_dataset(path, data=array, **kwargs)
                axes, unit = _axes_for(semantic_name, array.ndim)
                datasets[path] = {
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "axes": axes,
                    "unit": unit,
                    "sha256": _array_sha256(array),
                }

        config_payload = parsed.model_dump(mode="json")
        config_hash = sha256(_canonical_json(config_payload)).hexdigest()
        lock_path = Path(__file__).resolve().parents[2] / "uv.lock"
        lock_hash = _file_sha256(lock_path) if lock_path.is_file() else None
        hrf_provenance = result["ground_truth"].get("hrf_prior_provenance", {})
        manifest = {
            "schema_version": "1.0",
            "status": "complete",
            "config": config_payload,
            "config_sha256": config_hash,
            "created_utc": save_started.isoformat().replace("+00:00", "Z"),
            "datasets": datasets,
            "ground_truth_metadata": ground_metadata,
            "data_h5_sha256": _file_sha256(data_path),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": importlib.metadata.version("scipy"),
                "h5py": h5py.__version__,
                "git_commit": _git_commit(),
                "uv_lock_sha256": lock_hash,
            },
            "resources": {
                "author_or_manual_model_sha256": result["ground_truth"].get(
                    "model_source_sha256"
                ),
                "hrf_prior_sha256": hrf_provenance.get("sha256"),
                "spm_commit": hrf_provenance.get("spm_commit"),
            },
            "rng": result["ground_truth"].get("seed_map", {}),
            "stopping_reason": "completed",
            "save_duration_s": (
                datetime.now(timezone.utc) - save_started
            ).total_seconds(),
        }
        (temp / "manifest.json").write_bytes(_canonical_json(manifest) + b"\n")
        os.replace(temp, output)
    except Exception:
        if temp.exists():
            shutil.rmtree(temp)
        raise
    return RunArtifact(
        run_dir=output,
        manifest_path=output / "manifest.json",
        data_path=output / "data.h5",
        config_sha256=config_hash,
    )


def _read_manifest(run_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    directory = Path(run_dir).resolve()
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactError(f"missing manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactError(f"invalid manifest: {error}") from error
    if manifest.get("schema_version") != "1.0":
        raise ArtifactError("unsupported artifact schema")
    return directory, manifest


def load_generation(run_dir: str | Path) -> GenerationResult:
    directory, manifest = _read_manifest(run_dir)
    ground_truth = dict(manifest.get("ground_truth_metadata", {}))
    with h5py.File(directory / "data.h5", "r") as handle:
        observed = np.ascontiguousarray(handle["observed_signal"][...])
        for path in manifest["datasets"]:
            if path.startswith("ground_truth/"):
                ground_truth[path.split("/", 1)[1]] = np.ascontiguousarray(handle[path][...])
    return {
        "observed_signal": observed,
        "ground_truth": ground_truth,
        "generation_config": manifest["config"],
    }


def verify_generation(run_dir: str | Path) -> VerificationReport:
    errors: list[str] = []
    try:
        directory, manifest = _read_manifest(run_dir)
    except ArtifactError as error:
        return VerificationReport(False, (str(error),), 0)
    data_path = directory / "data.h5"
    if not data_path.is_file():
        return VerificationReport(False, ("missing data.h5",), 0)
    if _file_sha256(data_path) != manifest.get("data_h5_sha256"):
        errors.append("data.h5 hash mismatch")
    checked = 0
    try:
        with h5py.File(data_path, "r") as handle:
            for path, metadata in manifest.get("datasets", {}).items():
                checked += 1
                if path not in handle:
                    errors.append(f"missing dataset: {path}")
                    continue
                array = handle[path][...]
                if list(array.shape) != metadata["shape"] or str(array.dtype) != metadata["dtype"]:
                    errors.append(f"shape or dtype mismatch: {path}")
                if _array_sha256(array) != metadata["sha256"]:
                    errors.append(f"dataset hash mismatch: {path}")
    except OSError as error:
        errors.append(f"cannot read data.h5: {error}")
    expected_config_hash = sha256(_canonical_json(manifest.get("config"))).hexdigest()
    if expected_config_hash != manifest.get("config_sha256"):
        errors.append("config hash mismatch")
    return VerificationReport(not errors, tuple(errors), checked)


def replay_generation(run_dir: str | Path) -> ReplayReport:
    verification = verify_generation(run_dir)
    if not verification.valid:
        raise ArtifactError("artifact verification failed: " + "; ".join(verification.errors))
    saved = load_generation(run_dir)
    truth = saved["ground_truth"]
    regenerated = generate_rsfmri(
        saved["generation_config"],
        innovations={
            "initial_state": truth["initial_state"],
            "process_innovation": truth["process_innovation"],
            "observation_noise": truth["observation_noise"],
            "hrf_kernel": truth["hrf_kernel"],
        },
    )
    mismatches: list[str] = []
    checked = 1
    if not np.array_equal(saved["observed_signal"], regenerated["observed_signal"]):
        mismatches.append("observed_signal")
    for key, expected in truth.items():
        if isinstance(expected, np.ndarray):
            checked += 1
            if key not in regenerated["ground_truth"]:
                mismatches.append(f"missing:{key}")
            elif not np.array_equal(expected, regenerated["ground_truth"][key]):
                mismatches.append(key)
    return ReplayReport(not mismatches, tuple(mismatches), checked)

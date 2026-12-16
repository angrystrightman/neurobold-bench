"""Isolated exact OU--FIR--BOLD worker for the causal benchmark.

This module belongs to the pinned NumPy 1.26 generator environment.  The
causal-method environment communicates with it only through JSON and NPZ.
"""

from __future__ import annotations

import argparse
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

import numpy as np

from .author_fit import ModelParameters
from .config import SimulationSpec
from .dynamics import compute_model_metrics
from .hrf import FROZEN_HRF_PRIOR_SHA256, load_hrf_prior, sample_region_kernels
from .simulation import simulate_latent

WORKER_SCHEMA = "1.0"
MINIMUM_FREE_BYTES = 6 * 1024**3


class BenchmarkArtifactError(RuntimeError):
    """Raised when a benchmark artifact cannot be safely created or verified."""


def _canonical_json(value: Any) -> bytes:
    def convert(item: Any) -> Any:
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, complex):
            return {"real": item.real, "imag": item.imag}
        if isinstance(item, Mapping):
            return {str(key): convert(entry) for key, entry in item.items()}
        if isinstance(item, (list, tuple)):
            return [convert(entry) for entry in item]
        return item

    return json.dumps(
        convert(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(_canonical_json(list(array.shape)))
    digest.update(array.tobytes(order="C"))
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


def environment_probe() -> dict[str, Any]:
    lock_path = Path(__file__).resolve().parents[2] / "uv.lock"
    source_files = (
        Path(__file__),
        Path(__file__).with_name("dynamics.py"),
        Path(__file__).with_name("hrf.py"),
        Path(__file__).with_name("simulation.py"),
    )
    source_hashes = {path.name: _file_sha256(path) for path in source_files}
    return {
        "worker_schema": WORKER_SCHEMA,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "uv_lock_sha256": _file_sha256(lock_path),
        "git_commit": _git_commit(),
        "source_sha256": sha256(_canonical_json(source_hashes)).hexdigest(),
        "source_files": source_hashes,
        "hrf_prior_sha256": FROZEN_HRF_PRIOR_SHA256,
    }


def apply_causal_fir_full(
    latent_state_full: np.ndarray, kernels: np.ndarray
) -> np.ndarray:
    """Apply diagonal causal FIRs while retaining the prehistory segment."""

    latent = np.asarray(latent_state_full, dtype=np.float64)
    hrf = np.asarray(kernels, dtype=np.float64)
    if latent.ndim != 3:
        raise ValueError("latent_state_full must have (trial,time,region) axes")
    if hrf.ndim != 2 or hrf.shape[0] != latent.shape[2]:
        raise ValueError("kernels must have shape (region,lag)")
    if not np.isfinite(latent).all() or not np.isfinite(hrf).all():
        raise ValueError("latent state and kernels must be finite")
    output = np.empty_like(latent)
    for trial in range(latent.shape[0]):
        for region in range(latent.shape[2]):
            output[trial, :, region] = np.convolve(
                latent[trial, :, region], hrf[region], mode="full"
            )[: latent.shape[1]]
    return np.ascontiguousarray(output)


def generate_bold_bundle(
    *,
    A: np.ndarray,
    process_covariance: np.ndarray,
    frames: int,
    seed: int,
    burn_in_steps: int = 17,
    max_abs_state: float = 1.0,
    initial_state: np.ndarray | None = None,
    process_innovation: np.ndarray | None = None,
    hrf_kernel: np.ndarray | None = None,
    noise_base: np.ndarray | None = None,
) -> dict[str, Any]:
    """Generate one exact stationary OU trajectory and region-specific BOLD."""

    A_value = np.ascontiguousarray(np.asarray(A, dtype=np.float64))
    Qc = np.ascontiguousarray(np.asarray(process_covariance, dtype=np.float64))
    if frames < 1 or burn_in_steps < 17:
        raise ValueError("frames must be positive and FIR prehistory at least 17 steps")
    metrics = compute_model_metrics(A_value, Qc)
    model = ModelParameters(
        A=A_value,
        process_covariance=Qc,
        sigma2=None,
        stationary_covariance=metrics.stationary_covariance,
        dccov=metrics.dccov,
        entropy_production=metrics.entropy_production,
        source_sha256=sha256(A_value.tobytes() + Qc.tobytes()).hexdigest(),
        source={"kind": "assumed_or_extended", "mode": "causal_benchmark"},
    )
    spec = SimulationSpec(
        duration_s=float(frames),
        internal_dt_s=1.0,
        tr_s=1.0,
        trials=1,
        burn_in_s=float(burn_in_steps),
        initial_state="stationary",
        seed=seed,
        max_abs_state=max_abs_state,
    )
    latent = simulate_latent(
        model,
        spec,
        initial_states=initial_state,
        process_innovations=process_innovation,
    )
    root = np.random.SeedSequence(seed)
    children = root.spawn(4)
    hrf_seed = int(children[2].generate_state(1, dtype=np.uint64)[0])
    if hrf_kernel is None:
        prior = load_hrf_prior("builtin:spm12-r7771-10000")
        kernels = sample_region_kernels(prior, regions=A_value.shape[0], seed=hrf_seed)
    else:
        kernels = np.ascontiguousarray(np.asarray(hrf_kernel, dtype=np.float64))
    if kernels.shape != (A_value.shape[0], 18):
        raise ValueError("benchmark HRF kernels must have shape (region,18)")
    bold_full = apply_causal_fir_full(latent.latent_state_full, kernels)
    bold = np.ascontiguousarray(bold_full[:, burn_in_steps:])
    expected_shape = (1, frames, A_value.shape[0])
    if noise_base is None:
        observation_rng = np.random.Generator(np.random.PCG64(children[3]))
        base = observation_rng.standard_normal(expected_shape)
    else:
        base = np.ascontiguousarray(np.asarray(noise_base, dtype=np.float64))
        if base.shape != expected_shape or not np.isfinite(base).all():
            raise ValueError(f"noise_base must have shape {expected_shape}")
    return {
        "A": A_value,
        "process_covariance": Qc,
        "transition_matrix": latent.transition_matrix,
        "discrete_process_covariance": latent.discrete_process_covariance,
        "stationary_covariance": metrics.stationary_covariance,
        "dccov": metrics.dccov,
        "entropy_production": float(metrics.entropy_production or 0.0),
        "node_irreversibility": np.sum(np.abs(metrics.dccov), axis=1),
        "stability_eigenvalues": metrics.eigenvalues,
        "initial_state": latent.initial_state,
        "latent_state_full": latent.latent_state_full,
        "latent_state": latent.latent_state,
        "process_innovation": latent.process_innovation,
        "time_internal_full_s": latent.time_full_s,
        "time_internal_s": latent.time_analysis_s,
        "hrf_kernel": kernels,
        "bold_noiseless_full": bold_full,
        "bold_noiseless": bold,
        "time_bold_s": np.arange(frames, dtype=np.float64),
        "noise_base": np.ascontiguousarray(base),
        "sampled_internal_indices": burn_in_steps + np.arange(frames),
        "seed_map": {
            **latent.seed_map,
            "hrf_spawn_key": list(children[2].spawn_key),
            "hrf_seed": hrf_seed,
            "observation_spawn_key": list(children[3].spawn_key),
        },
        "burn_in_steps": burn_in_steps,
        "frames": frames,
        "seed": seed,
        "max_abs_state": max_abs_state,
        "lyapunov_residual": metrics.lyapunov_residual,
    }


def derive_bold_observation(
    bold_noiseless: np.ndarray,
    noise_base: np.ndarray,
    snr_db: float | None,
) -> dict[str, np.ndarray]:
    """Derive one paired clean/noisy BOLD observation from a frozen base."""

    bold = np.asarray(bold_noiseless, dtype=np.float64)
    base = np.asarray(noise_base, dtype=np.float64)
    if bold.shape != base.shape or bold.ndim != 3:
        raise ValueError("bold_noiseless and noise_base must share trial/time/region axes")
    power = np.var(bold, axis=(0, 1), ddof=0)
    if np.any(power <= 0):
        raise ValueError("BOLD must have positive variance in every region")
    if snr_db is None:
        gamma = np.zeros(bold.shape[2], dtype=np.float64)
        noise = np.zeros_like(bold)
        empirical = np.full(bold.shape[2], np.inf)
    else:
        if not np.isfinite(snr_db):
            raise ValueError("snr_db must be finite")
        ratio = 10.0 ** (snr_db / 10.0)
        gamma = power / ratio
        noise = base * np.sqrt(gamma)[None, None, :]
        empirical = 10.0 * np.log10(
            power / np.var(noise, axis=(0, 1), ddof=0)
        )
    signal = bold + noise
    mean = signal.mean(axis=(0, 1))
    std = signal.std(axis=(0, 1), ddof=0)
    if np.any(std <= 0):
        raise ValueError("observed BOLD must have positive variance in every region")
    return {
        "observation_noise": np.ascontiguousarray(noise),
        "observation_covariance": np.diag(gamma),
        "signal": np.ascontiguousarray(signal),
        "standardized": np.ascontiguousarray((signal - mean) / std),
        "preprocessing_mean": mean,
        "preprocessing_std": std,
        "empirical_snr_db": empirical,
    }


_GROUND_KEYS = (
    "A",
    "process_covariance",
    "transition_matrix",
    "discrete_process_covariance",
    "stationary_covariance",
    "dccov",
    "entropy_production",
    "node_irreversibility",
    "stability_eigenvalues",
)
_OPTIONAL_GROUND_KEYS = (
    "raw_W_target_source",
    "normalized_W_target_source",
    "direct_A_edge_source_target",
    "reachable_source_target",
    "reachable_indirect_nonedge",
    "unreachable_nonedge",
    "reverse_direct_edge",
)
_GENERATION_KEYS = (
    "initial_state",
    "latent_state_full",
    "latent_state",
    "process_innovation",
    "time_internal_full_s",
    "time_internal_s",
)
_BOLD_KEYS = (
    "hrf_kernel",
    "bold_noiseless_full",
    "bold_noiseless",
    "time_bold_s",
    "noise_base",
    "sampled_internal_indices",
)

_ARRAY_METADATA: dict[str, tuple[list[str], str]] = {
    "A": (["target", "source"], "s^-1"),
    "process_covariance": (["region", "region"], "neural_unit^2/s"),
    "transition_matrix": (["target", "source"], "1"),
    "discrete_process_covariance": (["region", "region"], "neural_unit^2"),
    "stationary_covariance": (["region", "region"], "neural_unit^2"),
    "dccov": (["region", "region"], "neural_unit^2/s"),
    "entropy_production": ([], "s^-1"),
    "node_irreversibility": (["region"], "neural_unit^2/s"),
    "stability_eigenvalues": (["mode"], "s^-1"),
    "raw_W_target_source": (["target", "source"], "relative_weight"),
    "normalized_W_target_source": (["target", "source"], "relative_weight"),
    "direct_A_edge_source_target": (["source", "target"], "boolean"),
    "reachable_source_target": (["source", "target"], "boolean"),
    "reachable_indirect_nonedge": (["source", "target"], "boolean"),
    "unreachable_nonedge": (["source", "target"], "boolean"),
    "reverse_direct_edge": (["source", "target"], "boolean"),
    "initial_state": (["trial", "region"], "neural_unit"),
    "latent_state_full": (["trial", "internal_time_full", "region"], "neural_unit"),
    "latent_state": (["trial", "internal_time", "region"], "neural_unit"),
    "process_innovation": (["trial", "transition", "region"], "neural_unit"),
    "time_internal_full_s": (["internal_time_full"], "s"),
    "time_internal_s": (["internal_time"], "s"),
    "hrf_kernel": (["region", "lag"], "percent_BOLD/neural_unit"),
    "bold_noiseless_full": (["trial", "bold_time_full", "region"], "percent_BOLD"),
    "bold_noiseless": (["trial", "bold_time", "region"], "percent_BOLD"),
    "time_bold_s": (["bold_time"], "s"),
    "noise_base": (["trial", "bold_time", "region"], "standard_normal"),
    "sampled_internal_indices": (["bold_time"], "internal_sample_index"),
}


def save_model_artifact(
    bundle: Mapping[str, Any], output_dir: str | Path, *, metadata: Mapping[str, Any]
) -> Path:
    output = Path(output_dir).resolve()
    if output.exists():
        raise BenchmarkArtifactError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < MINIMUM_FREE_BYTES:
        raise BenchmarkArtifactError("free disk below 6 GiB safety threshold")
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        groups = {
            "ground_truth.npz": _GROUND_KEYS
            + tuple(key for key in _OPTIONAL_GROUND_KEYS if key in bundle),
            "generation.npz": _GENERATION_KEYS,
            "bold_base.npz": _BOLD_KEYS,
        }
        datasets: dict[str, dict[str, Any]] = {}
        files: dict[str, str] = {}
        for filename, keys in groups.items():
            arrays = {key: np.asarray(bundle[key]) for key in keys}
            path = temp / filename
            np.savez_compressed(path, **arrays)
            files[filename] = _file_sha256(path)
            for key, array in arrays.items():
                axes, unit = _ARRAY_METADATA[key]
                datasets[f"{filename}:{key}"] = {
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "axes": axes,
                    "unit": unit,
                    "sha256": _array_sha256(array),
                }
        manifest = {
            "schema_version": WORKER_SCHEMA,
            "status": "complete",
            "metadata": dict(metadata),
            "bundle_metadata": {
                key: bundle[key]
                for key in (
                    "seed_map",
                    "burn_in_steps",
                    "frames",
                    "seed",
                    "max_abs_state",
                    "lyapunov_residual",
                )
            },
            "datasets": datasets,
            "files": files,
            "environment": environment_probe(),
            "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        (temp / "model.json").write_bytes(_canonical_json(manifest) + b"\n")
        os.replace(temp, output)
    except Exception:
        if temp.exists():
            shutil.rmtree(temp)
        raise
    return output


def _load_model_artifact(run_dir: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    directory = Path(run_dir).resolve()
    manifest_path = directory / "model.json"
    if not manifest_path.is_file():
        raise BenchmarkArtifactError(f"missing model.json: {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != WORKER_SCHEMA:
        raise BenchmarkArtifactError("unsupported model artifact schema")
    arrays: dict[str, np.ndarray] = {}
    for filename in ("ground_truth.npz", "generation.npz", "bold_base.npz"):
        path = directory / filename
        if not path.is_file():
            raise BenchmarkArtifactError(f"missing {filename}")
        with np.load(path, allow_pickle=False) as archive:
            arrays.update(
                {
                    key: (
                        np.array(archive[key], copy=True)
                        if archive[key].ndim == 0
                        else np.ascontiguousarray(archive[key])
                    )
                    for key in archive.files
                }
            )
    return manifest, arrays


def verify_model_artifact(run_dir: str | Path) -> dict[str, Any]:
    errors: list[str] = []
    try:
        manifest, arrays = _load_model_artifact(run_dir)
    except (BenchmarkArtifactError, OSError, json.JSONDecodeError, ValueError) as error:
        return {"valid": False, "errors": [str(error)], "checked_arrays": 0}
    directory = Path(run_dir).resolve()
    for filename, expected in manifest.get("files", {}).items():
        if _file_sha256(directory / filename) != expected:
            errors.append(f"file hash mismatch: {filename}")
    checked = 0
    for path_key, metadata in manifest.get("datasets", {}).items():
        checked += 1
        key = path_key.split(":", 1)[1]
        if key not in arrays:
            errors.append(f"missing dataset: {path_key}")
            continue
        array = arrays[key]
        if list(array.shape) != metadata["shape"] or str(array.dtype) != metadata["dtype"]:
            errors.append(f"shape or dtype mismatch: {path_key}")
        if _array_sha256(array) != metadata["sha256"]:
            errors.append(f"array hash mismatch: {path_key}")
    return {"valid": not errors, "errors": errors, "checked_arrays": checked}


def replay_model_artifact(run_dir: str | Path) -> dict[str, Any]:
    verification = verify_model_artifact(run_dir)
    if not verification["valid"]:
        raise BenchmarkArtifactError("artifact integrity failed")
    manifest, arrays = _load_model_artifact(run_dir)
    meta = manifest["bundle_metadata"]
    regenerated = generate_bold_bundle(
        A=arrays["A"],
        process_covariance=arrays["process_covariance"],
        frames=int(meta["frames"]),
        seed=int(meta["seed"]),
        burn_in_steps=int(meta["burn_in_steps"]),
        max_abs_state=float(meta["max_abs_state"]),
        initial_state=arrays["initial_state"],
        process_innovation=arrays["process_innovation"],
        hrf_kernel=arrays["hrf_kernel"],
        noise_base=arrays["noise_base"],
    )
    mismatches = [
        key
        for key, expected in arrays.items()
        if key in regenerated and not np.array_equal(expected, regenerated[key])
    ]
    return {
        "exact": not mismatches,
        "mismatched_arrays": mismatches,
        "checked_arrays": sum(key in regenerated for key in arrays),
    }


_OBSERVATION_METADATA: dict[str, tuple[list[str], str]] = {
    "noiseless_bold_sha256": ([], "sha256"),
    "noise_base_sha256": ([], "sha256"),
    "observation_noise": (["trial", "bold_time", "region"], "percent_BOLD"),
    "observation_covariance": (["region", "region"], "percent_BOLD^2"),
    "signal": (["trial", "bold_time", "region"], "percent_BOLD"),
    "standardized": (["trial", "bold_time", "region"], "z_score"),
    "preprocessing_mean": (["region"], "percent_BOLD"),
    "preprocessing_std": (["region"], "percent_BOLD"),
    "empirical_snr_db": (["region"], "dB"),
}


def save_observation_artifact(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    condition_id: str,
    snr_db: float | None,
) -> Path:
    """Create one immutable observation cell from a frozen model bundle."""

    model_path = Path(model_dir).resolve()
    output = Path(output_dir).resolve()
    if output.exists():
        raise BenchmarkArtifactError(f"output directory already exists: {output}")
    verification = verify_model_artifact(model_path)
    if not verification["valid"]:
        raise BenchmarkArtifactError("parent model artifact failed integrity verification")
    _, arrays = _load_model_artifact(model_path)
    observed = derive_bold_observation(
        arrays["bold_noiseless"], arrays["noise_base"], snr_db
    )
    arrays_to_save: dict[str, np.ndarray] = {
        "noiseless_bold_sha256": np.asarray(
            _array_sha256(arrays["bold_noiseless"]), dtype="U64"
        ),
        "noise_base_sha256": np.asarray(_array_sha256(arrays["noise_base"]), dtype="U64"),
        **observed,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < MINIMUM_FREE_BYTES:
        raise BenchmarkArtifactError("free disk below 6 GiB safety threshold")
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        data_path = temp / "observation.npz"
        np.savez_compressed(data_path, **arrays_to_save)
        datasets = {
            key: {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "axes": _OBSERVATION_METADATA[key][0],
                "unit": _OBSERVATION_METADATA[key][1],
                "sha256": _array_sha256(array),
            }
            for key, array in arrays_to_save.items()
        }
        manifest = {
            "schema_version": WORKER_SCHEMA,
            "status": "complete",
            "condition_id": condition_id,
            "snr_db": snr_db,
            "source": "bold",
            "parent_model_json_sha256": _file_sha256(model_path / "model.json"),
            "observation_npz_sha256": _file_sha256(data_path),
            "datasets": datasets,
        }
        (temp / "condition.json").write_bytes(_canonical_json(manifest) + b"\n")
        os.replace(temp, output)
    except Exception:
        if temp.exists():
            shutil.rmtree(temp)
        raise
    return output


def _load_observation_artifact(
    run_dir: str | Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    directory = Path(run_dir).resolve()
    try:
        manifest = json.loads((directory / "condition.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BenchmarkArtifactError(f"invalid condition artifact: {error}") from error
    if manifest.get("schema_version") != WORKER_SCHEMA:
        raise BenchmarkArtifactError("unsupported condition artifact schema")
    with np.load(directory / "observation.npz", allow_pickle=False) as archive:
        arrays = {
            key: (
                np.array(archive[key], copy=True)
                if archive[key].ndim == 0
                else np.ascontiguousarray(archive[key])
            )
            for key in archive.files
        }
    return manifest, arrays


def verify_observation_artifact(
    run_dir: str | Path, model_dir: str | Path
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        manifest, arrays = _load_observation_artifact(run_dir)
        _, model_arrays = _load_model_artifact(model_dir)
    except (BenchmarkArtifactError, OSError, ValueError) as error:
        return {"valid": False, "errors": [str(error)], "checked_arrays": 0}
    directory = Path(run_dir).resolve()
    model_path = Path(model_dir).resolve()
    if _file_sha256(directory / "observation.npz") != manifest.get("observation_npz_sha256"):
        errors.append("observation.npz hash mismatch")
    if _file_sha256(model_path / "model.json") != manifest.get("parent_model_json_sha256"):
        errors.append("parent model identity mismatch")
    checked = 0
    for key, metadata in manifest.get("datasets", {}).items():
        checked += 1
        if key not in arrays:
            errors.append(f"missing observation array: {key}")
            continue
        if _array_sha256(arrays[key]) != metadata["sha256"]:
            errors.append(f"observation array hash mismatch: {key}")
    if str(arrays.get("noiseless_bold_sha256")) != _array_sha256(model_arrays["bold_noiseless"]):
        errors.append("noiseless BOLD identity mismatch")
    if str(arrays.get("noise_base_sha256")) != _array_sha256(model_arrays["noise_base"]):
        errors.append("noise base identity mismatch")
    return {"valid": not errors, "errors": errors, "checked_arrays": checked}


def replay_observation_artifact(
    run_dir: str | Path, model_dir: str | Path
) -> dict[str, Any]:
    verification = verify_observation_artifact(run_dir, model_dir)
    if not verification["valid"]:
        raise BenchmarkArtifactError("condition artifact integrity failed")
    manifest, saved = _load_observation_artifact(run_dir)
    _, model_arrays = _load_model_artifact(model_dir)
    regenerated = derive_bold_observation(
        model_arrays["bold_noiseless"], model_arrays["noise_base"], manifest["snr_db"]
    )
    mismatches = [
        key for key, expected in regenerated.items() if not np.array_equal(expected, saved[key])
    ]
    return {
        "exact": not mismatches,
        "mismatched_arrays": mismatches,
        "checked_arrays": len(regenerated),
    }


def verify_screen_artifacts(run_dir: str | Path) -> dict[str, Any]:
    """Verify and replay every model/condition in one generator process."""

    directory = Path(run_dir).resolve()
    grid = json.loads((directory / "grid.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    models_exact = 0
    conditions_exact = 0
    for model in grid["models"]:
        model_dir = directory / "models" / model["model_id"]
        verification = verify_model_artifact(model_dir)
        if not verification["valid"]:
            errors.append(f"{model['model_id']}: integrity failed")
            continue
        replay = replay_model_artifact(model_dir)
        if replay["exact"]:
            models_exact += 1
        else:
            errors.append(f"{model['model_id']}: replay failed")
    for condition in grid["conditions"]:
        condition_dir = directory / "conditions" / condition["condition_id"]
        model_dir = directory / "models" / condition["model_id"]
        verification = verify_observation_artifact(condition_dir, model_dir)
        if not verification["valid"]:
            errors.append(f"{condition['condition_id']}: integrity failed")
            continue
        replay = replay_observation_artifact(condition_dir, model_dir)
        if replay["exact"]:
            conditions_exact += 1
        else:
            errors.append(f"{condition['condition_id']}: replay failed")
    return {
        "valid": not errors,
        "errors": errors,
        "models_replay_exact": models_exact,
        "conditions_replay_exact": conditions_exact,
    }


def _generate_from_request(request_path: Path, output: Path) -> dict[str, Any]:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("schema_version") != WORKER_SCHEMA:
        raise BenchmarkArtifactError("unsupported generation request schema")
    arrays_path = request_path.parent / request["parameters_npz"]
    with np.load(arrays_path, allow_pickle=False) as archive:
        A = archive["A"]
        Qc = archive["process_covariance"]
        extra_ground_truth = {
            key: np.ascontiguousarray(archive[key])
            for key in archive.files
            if key not in {"A", "process_covariance"}
        }
    bundle = generate_bold_bundle(
        A=A,
        process_covariance=Qc,
        frames=int(request["frames"]),
        seed=int(request["seed"]),
        burn_in_steps=int(request["burn_in_steps"]),
        max_abs_state=float(request["max_abs_state"]),
    )
    bundle.update(extra_ground_truth)
    save_model_artifact(bundle, output, metadata=request["metadata"])
    replay = replay_model_artifact(output)
    if not replay["exact"]:
        raise BenchmarkArtifactError(f"generation replay failed: {replay}")
    return {"status": "complete", "run_dir": str(output), "replay": replay}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dccov-benchmark-generator")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("probe")
    generate = subparsers.add_parser("generate")
    generate.add_argument("--request", type=Path, required=True)
    generate.add_argument("--out", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("run_dir", type=Path)
    replay = subparsers.add_parser("replay")
    replay.add_argument("run_dir", type=Path)
    observe = subparsers.add_parser("observe")
    observe.add_argument("--model", type=Path, required=True)
    observe.add_argument("--out", type=Path, required=True)
    observe.add_argument("--condition-id", required=True)
    observe.add_argument("--snr-db", default="clean")
    verify_observation = subparsers.add_parser("verify-observation")
    verify_observation.add_argument("run_dir", type=Path)
    verify_observation.add_argument("--model", type=Path, required=True)
    replay_observation = subparsers.add_parser("replay-observation")
    replay_observation.add_argument("run_dir", type=Path)
    replay_observation.add_argument("--model", type=Path, required=True)
    verify_screen = subparsers.add_parser("verify-screen")
    verify_screen.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    if args.command == "probe":
        payload = environment_probe()
    elif args.command == "generate":
        payload = _generate_from_request(args.request.resolve(), args.out.resolve())
    elif args.command == "verify":
        payload = verify_model_artifact(args.run_dir)
    elif args.command == "replay":
        payload = replay_model_artifact(args.run_dir)
    elif args.command == "observe":
        snr_db = None if args.snr_db == "clean" else float(args.snr_db)
        path = save_observation_artifact(
            args.model,
            args.out,
            condition_id=args.condition_id,
            snr_db=snr_db,
        )
        payload = {"status": "complete", "run_dir": str(path)}
    elif args.command == "verify-observation":
        payload = verify_observation_artifact(args.run_dir, args.model)
    elif args.command == "replay-observation":
        payload = replay_observation_artifact(args.run_dir, args.model)
    else:
        payload = verify_screen_artifacts(args.run_dir)
    print(json.dumps(payload, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

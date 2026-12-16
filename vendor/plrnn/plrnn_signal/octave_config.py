"""Creation of auditable MAT configuration files for Octave training."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Literal

from scipy.io import savemat


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_octave_config(
    *,
    mode: Literal["benchmark", "fmri"],
    data_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
    root: str | Path,
    latent_dim: int,
    seed: int,
    max_iter: int = 10,
    max_time: int = 0,
    regularization: float = 0.0,
    inputs_on: bool = True,
    image_digest: str = "unavailable",
) -> Path:
    """Write the scalar-struct contract consumed by ``run_from_env.m``."""

    if mode not in ("benchmark", "fmri"):
        raise ValueError("mode must be benchmark or fmri")
    if latent_dim <= 0 or max_iter <= 1 or max_time < 0 or seed < 0:
        raise ValueError(
            "latent_dim must be positive, seed and max_time must be nonnegative, "
            "and max_iter must exceed 1"
        )
    data = Path(data_path).resolve()
    destination = Path(config_path).resolve()
    training_output = Path(output_dir).resolve()
    project_root = Path(root).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    if training_output.exists():
        raise FileExistsError(training_output)
    if not data.is_file():
        raise FileNotFoundError(data)

    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        git_dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=project_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
    except (OSError, subprocess.CalledProcessError):
        git_commit = "unavailable"
        git_dirty = False

    payload = {
        "schema_version": "1.0",
        "mode": mode,
        "root": str(project_root),
        "data_path": str(data),
        "data_sha256": _sha256(data),
        "output_dir": str(training_output),
        "M": int(latent_dim),
        "seed": int(seed),
        "max_iter": int(max_iter),
        "max_time": int(max_time),
        "lambda": float(regularization if mode == "benchmark" else 0.0),
        "regularization": float(regularization),
        "inputs_on": bool(inputs_on),
        "image_digest": image_digest,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["config_hash"] = hashlib.sha256(canonical).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    savemat(destination, {"config": payload}, do_compression=True, oned_as="row")
    return destination

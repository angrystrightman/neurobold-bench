"""Bridge to the subject-level parameters released by Benozzo et al."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import solve_continuous_lyapunov

from .config import AuthorFitRef


AUTHOR_DATA_SHA256 = (
    "c3fc66ac2920925e84579ac680102b4042121e4f2956f958e29aa40d80542010"
)
_MOUSE_VARIANT_INDEX = {
    "original_fit": 0,
    "time_reversed_data_fit": 1,
    "symmetric_fit": 2,
}


class AuthorArtifactError(ValueError):
    """Raised when the released artifact cannot be interpreted safely."""


@dataclass(frozen=True)
class ModelParameters:
    A: np.ndarray
    process_covariance: np.ndarray
    sigma2: float | None
    stationary_covariance: np.ndarray
    dccov: np.ndarray
    entropy_production: float | None
    source_sha256: str
    source: dict[str, object]
    author_stationary_covariance: np.ndarray | None = None
    author_dccov: np.ndarray | None = None
    author_entropy_production: float | None = None
    stationary_covariance_residual: float = 0.0
    dccov_residual: float = 0.0
    entropy_residual: float = 0.0


def _digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_residual(actual: np.ndarray, expected: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(expected)), 1e-15)
    return float(np.linalg.norm(actual - expected) / denominator)


def load_author_fit(
    ref: AuthorFitRef, mat_path: str | Path | None = None
) -> ModelParameters:
    """Load and independently verify one released subject-level fit."""
    default_path = Path(__file__).resolve().parents[3] / "data" / "data.mat"
    path = Path(mat_path or ref.mat_path or default_path).resolve()
    if not path.is_file():
        raise AuthorArtifactError(f"author MAT artifact does not exist: {path}")
    source_digest = _digest(path)
    if source_digest != AUTHOR_DATA_SHA256:
        raise AuthorArtifactError(
            f"author MAT SHA-256 mismatch: expected {AUTHOR_DATA_SHA256}, "
            f"got {source_digest}"
        )

    data = loadmat(path, squeeze_me=True)
    suffix = {"mouse": "mouse", "mpi_lmbb": "human_lemon", "hcp": "human_hcp"}[
        ref.dataset
    ]
    A_all = np.asarray(data[f"A_{suffix}"], dtype=np.float64)
    sigma_all = np.asarray(data[f"sigma2_{suffix}"], dtype=np.float64)
    sigma_stationary_all = np.asarray(data[f"Sigma_{suffix}"], dtype=np.float64)
    dccov_all = np.asarray(data[f"S_{suffix}"], dtype=np.float64)
    entropy_all = np.asarray(data[f"H_{suffix}"], dtype=np.float64)

    subject_count = A_all.shape[0]
    if ref.subject_index >= subject_count:
        raise AuthorArtifactError(
            f"subject_index {ref.subject_index} is outside [0, {subject_count})"
        )

    if ref.dataset == "mouse":
        variant_index = _MOUSE_VARIANT_INDEX[ref.variant]
        A = A_all[ref.subject_index, :, :, variant_index]
        sigma2 = float(sigma_all[ref.subject_index, variant_index])
        author_sigma = sigma_stationary_all[ref.subject_index, :, :, variant_index]
        author_dccov = dccov_all[ref.subject_index, :, :, variant_index]
        author_entropy = float(entropy_all[ref.subject_index, variant_index])
    else:
        A = A_all[ref.subject_index]
        sigma2 = float(np.ravel(sigma_all)[ref.subject_index])
        author_sigma = sigma_stationary_all[ref.subject_index]
        author_dccov = dccov_all[ref.subject_index]
        author_entropy = float(np.ravel(entropy_all)[ref.subject_index])

    A = np.ascontiguousarray(A)
    process_covariance = np.eye(A.shape[0], dtype=np.float64) * sigma2
    stationary_covariance = solve_continuous_lyapunov(A, -process_covariance)
    stationary_covariance = 0.5 * (
        stationary_covariance + stationary_covariance.T
    )
    dccov = 0.5 * (
        A @ stationary_covariance - stationary_covariance @ A.T
    )
    entropy = float(
        -2.0 * np.trace(np.linalg.solve(process_covariance, A @ dccov))
    )

    return ModelParameters(
        A=A,
        process_covariance=process_covariance,
        sigma2=sigma2,
        stationary_covariance=stationary_covariance,
        dccov=dccov,
        entropy_production=entropy,
        source_sha256=source_digest,
        source={
            "kind": "author_artifact",
            "dataset": ref.dataset,
            "subject_index": ref.subject_index,
            "variant": ref.variant,
            "path": str(path),
        },
        author_stationary_covariance=np.ascontiguousarray(author_sigma),
        author_dccov=np.ascontiguousarray(author_dccov),
        author_entropy_production=author_entropy,
        stationary_covariance_residual=_relative_residual(
            stationary_covariance, author_sigma
        ),
        dccov_residual=_relative_residual(dccov, author_dccov),
        entropy_residual=abs(entropy - author_entropy)
        / max(abs(author_entropy), 1e-15),
    )

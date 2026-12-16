"""Continuous-time model validation, exact discretization and metrics."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

from .author_fit import ModelParameters


class DynamicsError(ValueError):
    """Raised when a continuous model is not a valid stable OU process."""


@dataclass(frozen=True)
class ModelMetrics:
    stationary_covariance: np.ndarray
    dccov: np.ndarray
    entropy_production: float | None
    eigenvalues: np.ndarray
    max_eigenvalue_real: float
    lyapunov_residual: float
    reversibility_residual: float


def _validate_square_finite(name: str, value: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise DynamicsError(f"{name} must be a square matrix")
    if not np.isfinite(array).all():
        raise DynamicsError(f"{name} must be finite")
    return array


def compute_model_metrics(A: np.ndarray, process_covariance: np.ndarray) -> ModelMetrics:
    """Validate a continuous OU model and compute steady-state quantities."""
    A = _validate_square_finite("A", A)
    Q = _validate_square_finite("process_covariance", process_covariance)
    if Q.shape != A.shape:
        raise DynamicsError("process_covariance must match A")
    symmetry_error = float(np.max(np.abs(Q - Q.T)))
    scale = max(float(np.max(np.abs(Q))), 1.0)
    if symmetry_error > 1e-12 * scale:
        raise DynamicsError("process_covariance must be symmetric")
    Q = 0.5 * (Q + Q.T)
    q_eigenvalues = np.linalg.eigvalsh(Q)
    if q_eigenvalues[0] < -1e-12 * scale:
        raise DynamicsError("process_covariance must be positive semidefinite")

    eigenvalues = np.linalg.eigvals(A)
    max_real = float(np.max(eigenvalues.real))
    if max_real >= 0.0:
        raise DynamicsError(
            "A must be stable: every eigenvalue must have negative real part"
        )

    sigma = solve_continuous_lyapunov(A, -Q)
    sigma = 0.5 * (sigma + sigma.T)
    sigma_scale = max(float(np.linalg.norm(sigma)), 1e-15)
    lyapunov_residual = float(
        np.linalg.norm(A @ sigma + sigma @ A.T + Q) / sigma_scale
    )
    if np.linalg.eigvalsh(sigma)[0] < -1e-10 * max(
        float(np.max(np.abs(sigma))), 1.0
    ):
        raise DynamicsError("stationary covariance is not positive semidefinite")

    dccov = 0.5 * (A @ sigma - sigma @ A.T)
    reversibility_residual = float(np.linalg.norm(dccov) / sigma_scale)
    if q_eigenvalues[0] <= 1e-12 * max(q_eigenvalues[-1], 1.0):
        entropy = None
    else:
        entropy = float(-2.0 * np.trace(np.linalg.solve(Q, A @ dccov)))
        if abs(entropy) < 1e-14:
            entropy = 0.0

    return ModelMetrics(
        stationary_covariance=np.ascontiguousarray(sigma),
        dccov=np.ascontiguousarray(dccov),
        entropy_production=entropy,
        eigenvalues=eigenvalues,
        max_eigenvalue_real=max_real,
        lyapunov_residual=lyapunov_residual,
        reversibility_residual=reversibility_residual,
    )


def discretize_ou(
    A: np.ndarray, process_covariance: np.ndarray, dt_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact sampled transition and innovation covariance via Van Loan."""
    if not np.isfinite(dt_s) or dt_s <= 0.0:
        raise DynamicsError("dt_s must be positive and finite")
    metrics = compute_model_metrics(A, process_covariance)
    del metrics
    A = np.asarray(A, dtype=np.float64)
    Q = np.asarray(process_covariance, dtype=np.float64)
    n = A.shape[0]
    block = np.zeros((2 * n, 2 * n), dtype=np.float64)
    block[:n, :n] = A
    block[:n, n:] = Q
    block[n:, n:] = -A.T
    exponential = expm(block * dt_s)
    transition = exponential[:n, :n]
    covariance = exponential[:n, n:] @ transition.T
    covariance = 0.5 * (covariance + covariance.T)
    covariance_scale = max(float(np.max(np.abs(covariance))), 1.0)
    values, vectors = np.linalg.eigh(covariance)
    if values[0] < -1e-10 * covariance_scale:
        raise DynamicsError("discrete innovation covariance is not PSD")
    if values[0] < 0.0:
        covariance = (vectors * np.maximum(values, 0.0)) @ vectors.T
        covariance = 0.5 * (covariance + covariance.T)
    return np.ascontiguousarray(transition), np.ascontiguousarray(covariance)


def derive_reversible_model(model: ModelParameters) -> ModelParameters:
    """Construct the Equation-4 detailed-balance model preserving Sigma and Qc."""
    sigma = model.stationary_covariance
    Q = model.process_covariance
    A_reversible = np.linalg.solve(sigma.T, (-0.5 * Q).T).T
    metrics = compute_model_metrics(A_reversible, Q)
    return replace(
        model,
        A=np.ascontiguousarray(A_reversible),
        stationary_covariance=metrics.stationary_covariance,
        dccov=metrics.dccov,
        entropy_production=metrics.entropy_production,
        source_sha256=f"derived:{model.source_sha256}",
        source={
            "kind": "assumed_or_extended",
            "derivation": "A_rev=-0.5*Qc@inv(Sigma)",
            "source": model.source,
        },
        author_stationary_covariance=None,
        author_dccov=None,
        author_entropy_production=None,
        stationary_covariance_residual=0.0,
        dccov_residual=0.0,
        entropy_residual=0.0,
    )


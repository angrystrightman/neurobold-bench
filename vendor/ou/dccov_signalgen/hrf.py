"""SPM12-r7771 Balloon-Windkessel impulse responses and FIR priors."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


FROZEN_HRF_PRIOR_SHA256 = (
    "f041a14622b3983b3e1399d65a54b34e4731ceb297820e8b689d5397928fb25f"
)


@dataclass(frozen=True)
class BalloonParameters:
    """Log-parameters used by ``spm_fx_fmri`` and ``spm_gx_fmri``."""

    decay_log: float = 0.0
    transit_log: float = 0.0
    epsilon_log: float = 0.0


@dataclass(frozen=True)
class HRFPrior:
    mean: np.ndarray
    covariance: np.ndarray
    pca_basis: np.ndarray
    pca_variance: np.ndarray
    samples: np.ndarray
    parameter_samples: np.ndarray
    sample_dt_s: float
    integration_dt_s: float
    seed: int
    provenance: dict[str, object]


def _balloon_derivative_array(
    state: np.ndarray,
    neural_input: float,
    decay_log: np.ndarray,
    transit_log: np.ndarray,
) -> np.ndarray:
    signal = state[..., 0]
    flow = np.exp(state[..., 1])
    volume = np.exp(state[..., 2])
    deoxy = np.exp(state[..., 3])
    decay = 0.64 * np.exp(decay_log)
    transit = 2.0 * np.exp(transit_log)
    outflow = volume ** (1.0 / 0.32)
    extraction = (1.0 - (1.0 - 0.4) ** (1.0 / flow)) / 0.4
    return np.stack(
        [
            neural_input - decay * signal - 0.32 * (flow - 1.0),
            signal / flow,
            (flow - outflow) / (transit * volume),
            (extraction * flow - outflow * deoxy / volume) / (transit * deoxy),
        ],
        axis=-1,
    )


def balloon_derivative(
    state: np.ndarray, neural_input: float, parameters: BalloonParameters
) -> np.ndarray:
    """Return the SPM hemodynamic state derivative in log coordinates."""
    vector = np.asarray(state, dtype=np.float64)
    if vector.shape != (4,) or not np.isfinite(vector).all():
        raise ValueError("state must be a finite four-vector")
    return _balloon_derivative_array(
        vector,
        float(neural_input),
        np.asarray(parameters.decay_log),
        np.asarray(parameters.transit_log),
    )


def _balloon_bold_array(state: np.ndarray, epsilon_log: np.ndarray) -> np.ndarray:
    volume = np.exp(state[..., 2])
    deoxy = np.exp(state[..., 3])
    epsilon = np.exp(epsilon_log)
    k1 = 4.3 * 40.3 * 0.4 * 0.04
    k2 = epsilon * 25.0 * 0.4 * 0.04
    k3 = 1.0 - epsilon
    return 4.0 * (
        k1 * (1.0 - deoxy)
        + k2 * (1.0 - deoxy / volume)
        + k3 * (1.0 - volume)
    )


def balloon_bold(state: np.ndarray, parameters: BalloonParameters) -> float:
    """Return SPM BOLD signal in percent units."""
    vector = np.asarray(state, dtype=np.float64)
    if vector.shape != (4,) or not np.isfinite(vector).all():
        raise ValueError("state must be a finite four-vector")
    return float(_balloon_bold_array(vector, np.asarray(parameters.epsilon_log)))


def _impulse_responses(
    parameter_samples: np.ndarray,
    *,
    taps: int,
    sample_dt_s: float,
    integration_dt_s: float,
) -> np.ndarray:
    if taps < 2:
        raise ValueError("taps must be at least two")
    ratio = sample_dt_s / integration_dt_s
    steps_per_sample = int(round(ratio))
    if not np.isclose(ratio, steps_per_sample, rtol=0.0, atol=1e-12):
        raise ValueError("sample_dt_s must be an integer multiple of integration_dt_s")
    parameters = np.asarray(parameter_samples, dtype=np.float64)
    if parameters.ndim != 2 or parameters.shape[1] != 3:
        raise ValueError("parameter_samples must have shape (sample, 3)")

    count = parameters.shape[0]
    state = np.zeros((count, 4), dtype=np.float64)
    responses = np.empty((count, taps), dtype=np.float64)
    responses[:, 0] = _balloon_bold_array(state, parameters[:, 2])
    total_microsteps = (taps - 1) * steps_per_sample
    for microstep in range(total_microsteps):
        time_s = microstep * integration_dt_s
        drive = 1.0 if time_s < sample_dt_s else 0.0
        k1 = _balloon_derivative_array(
            state, drive, parameters[:, 0], parameters[:, 1]
        )
        k2 = _balloon_derivative_array(
            state + 0.5 * integration_dt_s * k1,
            drive,
            parameters[:, 0],
            parameters[:, 1],
        )
        k3 = _balloon_derivative_array(
            state + 0.5 * integration_dt_s * k2,
            drive,
            parameters[:, 0],
            parameters[:, 1],
        )
        k4 = _balloon_derivative_array(
            state + integration_dt_s * k3,
            drive,
            parameters[:, 0],
            parameters[:, 1],
        )
        state = state + integration_dt_s * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        if not np.isfinite(state).all():
            raise RuntimeError("Balloon-Windkessel integration became non-finite")
        if (microstep + 1) % steps_per_sample == 0:
            tap = (microstep + 1) // steps_per_sample
            responses[:, tap] = _balloon_bold_array(state, parameters[:, 2])
    return responses


def impulse_response(
    parameters: BalloonParameters,
    *,
    taps: int = 18,
    sample_dt_s: float = 1.0,
    integration_dt_s: float = 0.0625,
) -> np.ndarray:
    """Construct one FIR using a one-sample unit neuronal input."""
    parameter_array = np.array(
        [[parameters.decay_log, parameters.transit_log, parameters.epsilon_log]],
        dtype=np.float64,
    )
    return _impulse_responses(
        parameter_array,
        taps=taps,
        sample_dt_s=sample_dt_s,
        integration_dt_s=integration_dt_s,
    )[0]


def build_hrf_prior(
    config: object | None = None,
    *,
    sample_count: int = 10_000,
    seed: int = 0,
    taps: int = 18,
    sample_dt_s: float | None = None,
    integration_dt_s: float = 0.0625,
) -> HRFPrior:
    """Reconstruct the Prando/SPM FIR prior from SPM log-parameter priors."""
    if config is not None:
        configured_dt = float(getattr(getattr(config, "observation"), "kernel_dt_s"))
        if sample_dt_s is not None and not np.isclose(sample_dt_s, configured_dt):
            raise ValueError("sample_dt_s conflicts with GeneratorConfig")
        sample_dt_s = configured_dt
    if sample_dt_s is None:
        sample_dt_s = 1.0
    if sample_count < 2:
        raise ValueError("sample_count must be at least two")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    # SPM12 dcm_fmri_priors: independent log-parameter variance 1/256.
    parameters = rng.normal(0.0, np.sqrt(1.0 / 256.0), (sample_count, 3))
    samples = _impulse_responses(
        parameters,
        taps=taps,
        sample_dt_s=sample_dt_s,
        integration_dt_s=integration_dt_s,
    )
    # Canonicalize below the cross-SPM tolerance so SIMD alignment, BLAS
    # reduction order and eigenvector sign do not alter a frozen resource.
    samples = np.round(samples, decimals=12)
    mean = np.round(np.mean(samples, axis=0), decimals=12)
    covariance = np.cov(samples, rowvar=False, ddof=1)
    covariance = np.round(0.5 * (covariance + covariance.T), decimals=12)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    basis = vectors[:, order]
    for column in range(basis.shape[1]):
        pivot = int(np.argmax(np.abs(basis[:, column])))
        if basis[pivot, column] < 0.0:
            basis[:, column] *= -1.0
    values = np.round(values, decimals=12)
    basis = np.round(basis, decimals=12)
    return HRFPrior(
        mean=np.ascontiguousarray(mean),
        covariance=np.ascontiguousarray(covariance),
        pca_basis=np.ascontiguousarray(basis),
        pca_variance=np.ascontiguousarray(values),
        samples=np.ascontiguousarray(samples),
        parameter_samples=np.ascontiguousarray(parameters),
        sample_dt_s=sample_dt_s,
        integration_dt_s=integration_dt_s,
        seed=seed,
        provenance={
            "status": "paper_informed_reconstruction",
            "spm_release": "SPM12 r7771",
            "spm_commit": "3085dac",
            "parameter_variance": 1.0 / 256.0,
            "impulse_semantics": "unit input for one sample interval",
            "integrator": "fixed-step classical RK4",
            "canonical_rounding_decimals": 12,
        },
    )


def sample_region_kernels(prior: HRFPrior, *, regions: int, seed: int) -> np.ndarray:
    """Draw region-specific FIRs from the reconstructed Gaussian prior."""
    if regions < 1:
        raise ValueError("regions must be positive")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    coefficients = rng.standard_normal((regions, prior.mean.size))
    factor = prior.pca_basis * np.sqrt(prior.pca_variance)
    return np.ascontiguousarray(prior.mean + coefficients @ factor.T)


def load_hrf_prior(resource: str | Path) -> HRFPrior:
    """Load a frozen numeric HRF-prior resource without pickle objects."""
    builtin = str(resource) == "builtin:spm12-r7771-10000"
    if builtin:
        path = Path(__file__).with_name("resources") / "hrf_prior_spm12_r7771_10000.npz"
    else:
        path = Path(resource).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"HRF prior resource does not exist: {path}")
    digest = sha256(path.read_bytes()).hexdigest()
    if builtin and digest != FROZEN_HRF_PRIOR_SHA256:
        raise ValueError(
            "built-in HRF prior SHA-256 mismatch: "
            f"expected {FROZEN_HRF_PRIOR_SHA256}, got {digest}"
        )
    with np.load(path, allow_pickle=False) as data:
        return HRFPrior(
            mean=np.ascontiguousarray(data["mean"]),
            covariance=np.ascontiguousarray(data["covariance"]),
            pca_basis=np.ascontiguousarray(data["pca_basis"]),
            pca_variance=np.ascontiguousarray(data["pca_variance"]),
            samples=np.empty((0, data["mean"].size), dtype=np.float64),
            parameter_samples=np.empty((0, 3), dtype=np.float64),
            sample_dt_s=float(data["sample_dt_s"]),
            integration_dt_s=float(data["integration_dt_s"]),
            seed=int(data["seed"]),
            provenance={
                "status": "paper_informed_reconstruction",
                "spm_release": "SPM12 r7771",
                "spm_commit": "3085dac",
                "sample_count": int(data["sample_count"]),
                "resource": str(path),
                "sha256": digest,
            },
        )

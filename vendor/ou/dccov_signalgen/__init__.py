"""Forward generation for linear dC-Cov rsfMRI models."""

from .author_fit import ModelParameters, load_author_fit
from .config import (
    AuthorFitRef,
    ArrayRef,
    ContinuousLinearDynamics,
    FIRObservation,
    GeneratorConfig,
    ParameterProvenance,
    SimulationSpec,
    load_config,
)
from .generator import GenerationResult, ValidationReport, generate_rsfmri, validate_config
from .hrf import HRFPrior, build_hrf_prior, load_hrf_prior
from .artifact import (
    ReplayReport,
    RunArtifact,
    VerificationReport,
    load_generation,
    replay_generation,
    save_generation,
    verify_generation,
)
from .diagnostics import DiagnosticReport, diagnose_generation
from .visualization import visualize_comparison, visualize_generation
from .dynamics import derive_reversible_model
from .benchmark_worker import generate_bold_bundle

__all__ = [
    "AuthorFitRef",
    "ArrayRef",
    "ContinuousLinearDynamics",
    "FIRObservation",
    "DiagnosticReport",
    "GeneratorConfig",
    "GenerationResult",
    "HRFPrior",
    "ModelParameters",
    "ParameterProvenance",
    "ReplayReport",
    "RunArtifact",
    "SimulationSpec",
    "ValidationReport",
    "VerificationReport",
    "build_hrf_prior",
    "generate_rsfmri",
    "generate_bold_bundle",
    "diagnose_generation",
    "derive_reversible_model",
    "load_generation",
    "load_hrf_prior",
    "load_author_fit",
    "load_config",
    "replay_generation",
    "save_generation",
    "validate_config",
    "verify_generation",
    "visualize_generation",
    "visualize_comparison",
]

"""Public interface for the PLRNN signal generator."""

from .artifacts import RunArtifact, ReplayReport, load_fit, replay_run, save_run
from .config import (
    BoldObservation,
    DirectObservation,
    Dynamics,
    GeneratorConfig,
    LorenzDynamics,
    PLRNNDynamics,
    SimulationSpec,
    VanDerPolDynamics,
    ValidationReport,
    load_config,
    validate_config,
)
from .diagnostics import DiagnosticReport, diagnose_run
from .observation import BoldObservationResult, apply_bold_observation, spm_hrf
from .simulation import SimulationResult, simulate

__all__ = [
    "BoldObservation",
    "BoldObservationResult",
    "DirectObservation",
    "DiagnosticReport",
    "Dynamics",
    "GeneratorConfig",
    "LorenzDynamics",
    "PLRNNDynamics",
    "ReplayReport",
    "RunArtifact",
    "SimulationSpec",
    "SimulationResult",
    "ValidationReport",
    "VanDerPolDynamics",
    "apply_bold_observation",
    "load_config",
    "load_fit",
    "diagnose_run",
    "replay_run",
    "save_run",
    "simulate",
    "spm_hrf",
    "validate_config",
]

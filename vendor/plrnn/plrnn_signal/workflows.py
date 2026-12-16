"""Reproducible configuration transformations for fitted-model generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .artifacts import load_fit
from .config import BoldObservation, GeneratorConfig, SimulationSpec


def generation_config_from_fit(
    fit_path: str | Path,
    *,
    steps: int,
    burn_in: int = 0,
    seed: int = 0,
    max_abs_state: float = 1e6,
    zero_inputs: bool = False,
    zero_nuisance: bool = False,
) -> GeneratorConfig:
    """Build a generation config while explicitly controlling fitted conditions."""

    fitted = load_fit(fit_path)
    total = steps + burn_in
    fitted_inputs = fitted.simulation.inputs
    if zero_inputs:
        inputs = np.zeros((total, fitted.dynamics.C.shape[1]), dtype=np.float64)
    elif fitted_inputs is not None and fitted_inputs.shape[-2] == total:
        inputs = fitted_inputs.copy()
    else:
        raise ValueError(
            "fitted inputs do not match requested duration; pass zero_inputs=True "
            "or request the original fitted length"
        )
    simulation = SimulationSpec(
        steps=steps,
        burn_in=burn_in,
        trials=1,
        seed=seed,
        inputs=inputs,
        max_abs_state=max_abs_state,
    )
    observation = fitted.observation
    if isinstance(observation, BoldObservation):
        if zero_nuisance:
            nuisance = np.zeros((total, observation.J.shape[1]), dtype=np.float64)
        elif observation.nuisance.shape[-2] == total:
            nuisance = observation.nuisance.copy()
        else:
            raise ValueError(
                "fitted nuisance does not match requested duration; pass "
                "zero_nuisance=True or request the original fitted length"
            )
        observation = observation.model_copy(update={"nuisance": nuisance}, deep=True)
    return GeneratorConfig(
        schema_version=fitted.schema_version,
        dynamics=fitted.dynamics.model_copy(deep=True),
        simulation=simulation,
        observation=observation.model_copy(deep=True),
    )

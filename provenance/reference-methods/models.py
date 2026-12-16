"""Data contracts shared by the frozen method wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

MethodStatus = Literal["completed", "failed", "timeout", "invalid_output"]
Directionality = Literal["directed", "symmetric"]


@dataclass(frozen=True, slots=True)
class BenchmarkInput:
    """The only representation accepted by causal-discovery methods."""

    standardized_time_node: np.ndarray
    true_graph_source_target: np.ndarray
    node_ids: tuple[int, ...]
    source: Literal["bold"] = "bold"

    def __post_init__(self) -> None:
        data = np.asarray(self.standardized_time_node)
        truth = np.asarray(self.true_graph_source_target)
        if self.source != "bold":
            raise ValueError("benchmark method input source must be 'bold'")
        if data.ndim != 2:
            raise ValueError("standardized_time_node must have shape (time, node)")
        if not np.all(np.isfinite(data)):
            raise ValueError("standardized_time_node must be finite")
        if truth.shape != (data.shape[1], data.shape[1]):
            raise ValueError("true graph shape must match the node dimension")
        if len(self.node_ids) != data.shape[1]:
            raise ValueError("node_ids length must match the node dimension")


@dataclass(frozen=True, slots=True)
class MethodResult:
    method: str
    backend: str
    score_source_target: np.ndarray | None
    directionality: Directionality
    status: MethodStatus
    runtime_seconds: float
    metadata: dict[str, Any]
    error: str | None

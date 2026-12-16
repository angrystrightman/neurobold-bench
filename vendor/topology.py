"""Audited Junjie-derived topology factories.

The factory is behaviorally frozen from PLRNN Phase D.  Matrices always use
``[target, source]`` axes; edge tuples use ``(source, target)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

TopologyName = Literal[
    "S1_random_dag",
    "S2_chain_amplify",
    "S3_common_cause",
    "S4_bidirectional",
    "S5_hub_dominant",
]

TOPOLOGY_NAMES: tuple[TopologyName, ...] = (
    "S1_random_dag",
    "S2_chain_amplify",
    "S3_common_cause",
    "S4_bidirectional",
    "S5_hub_dominant",
)

JUNJIE_TOPOLOGY_SOURCE_SHA256 = (
    "60558d1b1a28545fcbe4b5107dc6450dc74b94ae02c822906dac3ed21b8bfd20"
)
PHASE_D_TOPOLOGY_SHA256 = (
    "e330419ef97e54e6a0d203e29b014f1ddb018330922f9dcdc19984e32d58554a"
)


@dataclass(frozen=True, slots=True)
class TopologyInstance:
    name: TopologyName
    n_nodes: int
    seed: int
    node_order: tuple[int, ...]
    raw_W_target_source: np.ndarray
    edges_source_target: tuple[tuple[int, int], ...]
    direct_edges: tuple[tuple[int, int], ...]
    indirect_edges: tuple[tuple[int, int], ...]
    spurious_pairs: tuple[tuple[int, int], ...]
    reciprocal_pairs: tuple[tuple[int, int], ...]
    hub_nodes: tuple[int, ...]
    hub_origin_edges: tuple[tuple[int, int], ...]
    target_to_target_edges: tuple[tuple[int, int], ...]
    in_degree: tuple[int, ...]
    out_degree: tuple[int, ...]
    density: float

    @property
    def edge_count(self) -> int:
        return len(self.edges_source_target)

    def normalized_W_target_source(self) -> np.ndarray:
        mask = self.raw_W_target_source != 0
        if not np.any(mask):
            raise ValueError("topology must contain at least one edge")
        return np.ascontiguousarray(
            self.raw_W_target_source / float(self.raw_W_target_source[mask].mean())
        )


def _edge_metadata(W: np.ndarray) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
    tuple[int, ...],
    tuple[int, ...],
    float,
]:
    graph = W.T != 0
    edges = tuple((int(source), int(target)) for source, target in np.argwhere(graph))
    reciprocal = tuple(
        (source, target)
        for source in range(W.shape[0])
        for target in range(source + 1, W.shape[0])
        if graph[source, target] and graph[target, source]
    )
    in_degree = tuple(int(value) for value in graph.sum(axis=0))
    out_degree = tuple(int(value) for value in graph.sum(axis=1))
    density = len(edges) / (W.shape[0] * (W.shape[0] - 1))
    return edges, reciprocal, in_degree, out_degree, density


def build_topology(name: TopologyName, n_nodes: int, seed: int) -> TopologyInstance:
    """Reproduce a delivered topology draw without importing coworker code."""

    if name not in TOPOLOGY_NAMES:
        raise ValueError(f"unknown topology: {name}")
    if n_nodes < 2:
        raise ValueError("n_nodes must be at least two")
    rng = np.random.default_rng(seed)
    W = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    order = rng.permutation(n_nodes)
    direct: list[tuple[int, int]] = []
    indirect: list[tuple[int, int]] = []
    spurious: list[tuple[int, int]] = []
    hub_nodes: tuple[int, ...] = ()
    hub_origin: list[tuple[int, int]] = []
    target_to_target: list[tuple[int, int]] = []

    if name in {"S1_random_dag", "S4_bidirectional"}:
        maximum = n_nodes * (n_nodes - 1) / 2
        target_edges = max(3, int(n_nodes * 5 / 2))
        target_edges = min(target_edges, int(maximum * 0.3))
        probability = target_edges / maximum
        original_edges: list[tuple[int, int]] = []
        for first in range(n_nodes):
            for second in range(first + 1, n_nodes):
                if rng.random() < probability:
                    source, target = int(order[first]), int(order[second])
                    W[target, source] = rng.uniform(1.5, 4.0)
                    original_edges.append((source, target))
        if len(original_edges) < 2:
            source, target = int(order[0]), int(order[1])
            W[target, source] = 3.0
            original_edges.append((source, target))
        direct.extend(original_edges)
        if name == "S4_bidirectional":
            count = max(1, int(len(original_edges) * 0.15))
            chosen = rng.choice(
                len(original_edges), size=min(count, len(original_edges)), replace=False
            )
            for index in np.atleast_1d(chosen):
                source, target = original_edges[int(index)]
                W[source, target] = rng.uniform(1.0, 2.5)

    elif name == "S2_chain_amplify":
        chain_length = min(5, n_nodes)
        chain_count = max(1, n_nodes // chain_length)
        for chain_index in range(chain_count):
            nodes = order[chain_index * chain_length : (chain_index + 1) * chain_length]
            if len(nodes) < 2:
                break
            for edge_index in range(len(nodes) - 1):
                source, target = int(nodes[edge_index]), int(nodes[edge_index + 1])
                W[target, source] = rng.uniform(2.0, 4.0)
                direct.append((source, target))
            for edge_index in range(len(nodes) - 2):
                indirect.append((int(nodes[edge_index]), int(nodes[edge_index + 2])))
        remaining = order[chain_count * chain_length :]
        for index, node in enumerate(remaining):
            tail_index = (index % chain_count) * chain_length + chain_length - 1
            tail = int(order[tail_index]) if tail_index < n_nodes else int(order[0])
            target = int(node)
            if target != tail and W[target, tail] == 0 and W[tail, target] == 0:
                W[target, tail] = rng.uniform(1.5, 3.0)
                direct.append((tail, target))

    elif name == "S3_common_cause":
        hub_count = max(1, min(n_nodes // 5, 10))
        hubs = order[:hub_count]
        targets = order[hub_count:]
        for hub in hubs:
            target_count = max(2, len(targets) // hub_count + int(rng.integers(-1, 2)))
            target_count = min(target_count, len(targets))
            if target_count < 1:
                target_count = 1
            chosen = rng.choice(targets, size=target_count, replace=False)
            for target in chosen:
                W[int(target), int(hub)] = rng.uniform(2.0, 4.0)
                direct.append((int(hub), int(target)))
            for first in range(len(chosen)):
                for second in range(first + 1, len(chosen)):
                    left, right = int(chosen[first]), int(chosen[second])
                    if W[right, left] == 0 and W[left, right] == 0:
                        spurious.append((left, right))

    else:
        hub_count = max(1, min(3, n_nodes // 10))
        hubs = order[:hub_count]
        hub_nodes = tuple(int(value) for value in hubs)
        targets = order[hub_count:]
        for hub in hubs:
            target_count = max(2, int(len(targets) * rng.uniform(0.2, 0.35)))
            if n_nodes <= 10:
                target_count = max(target_count, n_nodes - hub_count - 1)
            target_count = min(target_count, len(targets))
            if target_count < 1:
                target_count = 1
            chosen = rng.choice(targets, size=target_count, replace=False)
            for target in chosen:
                W[int(target), int(hub)] = rng.uniform(2.0, 5.0)
                edge = (int(hub), int(target))
                direct.append(edge)
                hub_origin.append(edge)
            if len(targets) > 2:
                for first in range(len(targets)):
                    for second in range(first + 1, len(targets)):
                        if rng.random() < 0.03:
                            source, target = int(targets[first]), int(targets[second])
                            W[target, source] = rng.uniform(1.0, 2.5)
                            edge = (source, target)
                            direct.append(edge)
                            target_to_target.append(edge)

    W = np.ascontiguousarray(W)
    edges, reciprocal, in_degree, out_degree, density = _edge_metadata(W)
    return TopologyInstance(
        name=name,
        n_nodes=n_nodes,
        seed=seed,
        node_order=tuple(int(value) for value in order),
        raw_W_target_source=W,
        edges_source_target=edges,
        direct_edges=tuple(direct),
        indirect_edges=tuple(indirect),
        spurious_pairs=tuple(spurious),
        reciprocal_pairs=reciprocal,
        hub_nodes=hub_nodes,
        hub_origin_edges=tuple(hub_origin),
        target_to_target_edges=tuple(target_to_target),
        in_degree=in_degree,
        out_degree=out_degree,
        density=density,
    )

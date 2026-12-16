"""Frozen causal-discovery wrappers with ``score[source, target]`` semantics."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from time import perf_counter
from typing import Callable

import numpy as np

from .ccm import convergence_score, select_dimension, select_tau
from .environment import EXPECTED_BACKENDS, probe_backends
from .models import BenchmarkInput, MethodResult
from .provenance import JUNJIE_CCM_SOURCE_ID


def _completed(
    method: str,
    backend: str,
    score: np.ndarray,
    directionality: str,
    started: float,
    metadata: dict[str, object] | None = None,
) -> MethodResult:
    value = np.asarray(score, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError(f"{method} returned non-square score shape {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{method} returned non-finite scores")
    value = value.copy()
    np.fill_diagonal(value, 0.0)
    return MethodResult(
        method=method,
        backend=backend,
        score_source_target=value,
        directionality=directionality,  # type: ignore[arg-type]
        status="completed",
        runtime_seconds=perf_counter() - started,
        metadata={} if metadata is None else metadata,
        error=None,
    )


def run_pc(data_time_node: np.ndarray) -> MethodResult:
    from causallearn.search.ConstraintBased.PC import pc

    started = perf_counter()
    graph = pc(
        np.asarray(data_time_node),
        alpha=0.05,
        indep_test="fisherz",
        stable=True,
        verbose=False,
        show_progress=False,
    ).G.graph
    adjacent = (graph != 0) & (graph.T != 0)
    score = adjacent.astype(np.float64)
    np.fill_diagonal(score, 0.0)
    return _completed("pc", EXPECTED_BACKENDS["pc"], score, "symmetric", started)


def run_lingam(data_time_node: np.ndarray) -> MethodResult:
    from lingam import DirectLiNGAM

    started = perf_counter()
    model = DirectLiNGAM(random_state=20260625)
    model.fit(np.asarray(data_time_node))
    coefficients_target_source = np.asarray(model.adjacency_matrix_, dtype=np.float64)
    score = np.abs(coefficients_target_source).T
    return _completed(
        "lingam",
        EXPECTED_BACKENDS["lingam"],
        score,
        "directed",
        started,
        {"causal_order": [int(value) for value in model.causal_order_]},
    )


def run_dagma(data_time_node: np.ndarray) -> MethodResult:
    from dagma.linear import DagmaLinear

    started = perf_counter()
    model = DagmaLinear(loss_type="l2", verbose=False)
    score = np.abs(model.fit(np.asarray(data_time_node), lambda1=0.05, w_threshold=0.0))
    return _completed("dagma", EXPECTED_BACKENDS["dagma"], score, "directed", started)


def run_granger(data_time_node: np.ndarray) -> MethodResult:
    from statsmodels.tsa.stattools import grangercausalitytests

    started = perf_counter()
    data = np.asarray(data_time_node)
    count = data.shape[1]
    score = np.zeros((count, count), dtype=np.float64)
    best_lag = np.zeros((count, count), dtype=np.int64)
    for source in range(count):
        for target in range(count):
            if source == target:
                continue
            with redirect_stdout(io.StringIO()):
                tests = grangercausalitytests(
                    np.column_stack([data[:, target], data[:, source]]), maxlag=3
                )
            values = [float(tests[lag][0]["ssr_ftest"][0]) for lag in range(1, 4)]
            selected = int(np.argmax(values)) + 1
            score[source, target] = values[selected - 1]
            best_lag[source, target] = selected
    return _completed(
        "granger",
        EXPECTED_BACKENDS["granger"],
        score,
        "directed",
        started,
        {"best_lag_source_target": best_lag.tolist(), "max_lag": 3},
    )


def run_pcmci_plus(data_time_node: np.ndarray) -> MethodResult:
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    started = perf_counter()
    data = np.asarray(data_time_node)
    dataframe = pp.DataFrame(data, var_names=[f"x{index}" for index in range(data.shape[1])])
    pcmci = PCMCI(
        dataframe=dataframe,
        cond_ind_test=ParCorr(significance="analytic"),
        verbosity=0,
    )
    output = pcmci.run_pcmciplus(tau_min=0, tau_max=3, pc_alpha=0.05)
    values = np.asarray(output["val_matrix"], dtype=np.float64)
    count = values.shape[0]
    score = np.zeros((count, count), dtype=np.float64)
    best_lag = np.zeros((count, count), dtype=np.int64)
    for source in range(count):
        for target in range(count):
            if source == target:
                continue
            selected = int(np.argmax(np.abs(values[source, target, 1:]))) + 1
            score[source, target] = abs(values[source, target, selected])
            best_lag[source, target] = selected
    return _completed(
        "pcmci_plus",
        EXPECTED_BACKENDS["pcmci_plus"],
        score,
        "directed",
        started,
        {"best_lag_source_target": best_lag.tolist(), "tau_max": 3},
    )


def _discretize(values: np.ndarray, bins: int = 6) -> np.ndarray:
    boundaries = np.quantile(values, np.linspace(0.0, 1.0, bins + 1))
    boundaries[0] -= 1e-12
    boundaries[-1] += 1e-12
    return (np.digitize(values, boundaries) - 1).astype(np.int32)


def run_transfer_entropy(data_time_node: np.ndarray) -> MethodResult:
    from pyinform import transfer_entropy

    started = perf_counter()
    data = np.asarray(data_time_node)
    discrete = np.column_stack([_discretize(data[:, index]) for index in range(data.shape[1])])
    count = data.shape[1]
    score = np.zeros((count, count), dtype=np.float64)
    for source in range(count):
        for target in range(count):
            if source != target:
                score[source, target] = transfer_entropy(
                    discrete[:, source], discrete[:, target], k=1
                )
    return _completed(
        "transfer_entropy",
        EXPECTED_BACKENDS["transfer_entropy"],
        score,
        "directed",
        started,
        {"bins": 6, "history_k": 1},
    )


def run_ccm(data_time_node: np.ndarray) -> MethodResult:
    started = perf_counter()
    data = np.asarray(data_time_node)
    count = data.shape[1]
    score = np.zeros((count, count), dtype=np.float64)
    selection: dict[str, object] = {}
    for target in range(count):
        target_series = data[:, target]
        tau = select_tau(target_series, max_lag=min(50, len(data) // 10))
        dimension, dimension_scores = select_dimension(target_series, tau)
        selection[str(target)] = {
            "tau": tau,
            "dimension": dimension,
            "dimension_scores": {str(key): value for key, value in dimension_scores.items()},
        }
        for source in range(count):
            if source == target:
                continue
            value, metadata = convergence_score(
                target_series,
                data[:, source],
                dimension,
                tau,
                seed=20260625 + source * count + target,
            )
            score[source, target] = max(0.0, value)
            selection[f"{source}->{target}"] = metadata
    return _completed(
        "ccm",
        EXPECTED_BACKENDS["ccm"],
        score,
        "directed",
        started,
        {"selection": selection, "source_id": JUNJIE_CCM_SOURCE_ID},
    )


METHOD_RUNNERS: tuple[tuple[str, Callable[[np.ndarray], MethodResult]], ...] = (
    ("pc", run_pc),
    ("lingam", run_lingam),
    ("dagma", run_dagma),
    ("granger", run_granger),
    ("pcmci_plus", run_pcmci_plus),
    ("transfer_entropy", run_transfer_entropy),
    ("ccm", run_ccm),
)


def run_method_suite(
    data: BenchmarkInput,
    *,
    strict_backends: bool = True,
) -> dict[str, MethodResult]:
    """Run all methods serially and preserve failures without fake scores."""

    if not strict_backends:
        raise ValueError("fallback backends are not supported")
    if data.source != "bold":
        raise ValueError("only standardized BOLD may enter the method suite")
    probe_backends()
    results: dict[str, MethodResult] = {}
    for method, runner in METHOD_RUNNERS:
        started = perf_counter()
        try:
            results[method] = runner(data.standardized_time_node)
        except Exception as error:  # preserve the other six methods
            results[method] = MethodResult(
                method=method,
                backend=EXPECTED_BACKENDS[method],
                score_source_target=None,
                directionality="symmetric" if method == "pc" else "directed",
                status="failed",
                runtime_seconds=perf_counter() - started,
                metadata={},
                error=f"{type(error).__name__}: {error}",
            )
    return results

"""Capability-aware direct-A-edge evaluation for saved score matrices."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def _mean_or_none(values: np.ndarray) -> float | None:
    return float(np.mean(values)) if values.size else None


def evaluate_score_matrix(
    score_source_target: np.ndarray | None,
    masks: Mapping[str, np.ndarray],
    *,
    directionality: str,
) -> dict[str, Any]:
    """Evaluate direct A edges without conflating directed and skeleton tasks."""

    if score_source_target is None:
        raise ValueError("score is required for completed evaluation")
    score = np.asarray(score_source_target, dtype=np.float64)
    direct = np.asarray(masks["direct_A_edge_source_target"], dtype=bool)
    if score.shape != direct.shape or score.ndim != 2 or score.shape[0] != score.shape[1]:
        raise ValueError("score shape must match square direct-edge ground truth")
    if not np.isfinite(score).all():
        raise ValueError("score must be finite")
    n_nodes = score.shape[0]
    off_diagonal = ~np.eye(n_nodes, dtype=bool)
    if directionality == "symmetric":
        if not np.allclose(score, score.T, rtol=0.0, atol=1e-12):
            raise ValueError("symmetric method returned an asymmetric score")
        selector = np.triu(np.ones_like(direct, dtype=bool), k=1)
        truth_matrix = direct | direct.T
        score_matrix = np.maximum(score, score.T)
    elif directionality == "directed":
        selector = off_diagonal
        truth_matrix = direct
        score_matrix = score
    else:
        raise ValueError(f"unknown directionality: {directionality}")
    labels = truth_matrix[selector].astype(np.uint8)
    values = score_matrix[selector]
    positives = int(labels.sum())
    if positives == 0 or positives == labels.size:
        auroc = None
    else:
        auroc = float(roc_auc_score(labels, values))
    auprc = float(average_precision_score(labels, values)) if positives else None
    prevalence = positives / labels.size
    lift = None if auprc is None or prevalence == 0 else auprc / prevalence
    edge_count = positives
    if edge_count:
        selected = np.argsort(-values, kind="stable")[:edge_count]
        precision_at_edge_count = float(labels[selected].mean())
        precision, recall, _ = precision_recall_curve(labels, values)
        denominator = precision + recall
        f1 = np.divide(
            2.0 * precision * recall,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        oracle_best_f1 = float(np.max(f1))
    else:
        precision_at_edge_count = None
        oracle_best_f1 = None

    indirect = np.asarray(masks["reachable_indirect_nonedge"], dtype=bool)
    unreachable = np.asarray(masks["unreachable_nonedge"], dtype=bool)
    reverse = np.asarray(masks["reverse_direct_edge"], dtype=bool)
    if directionality == "directed":
        nonreciprocal = direct & ~direct.T
        forward_minus_reverse = _mean_or_none(
            score[nonreciprocal] - score.T[nonreciprocal]
        )
        true_mean = _mean_or_none(score[direct])
        reverse_mean = _mean_or_none(score[reverse])
        indirect_mean = _mean_or_none(score[indirect])
        unreachable_mean = _mean_or_none(score[unreachable])
    else:
        forward_minus_reverse = None
        true_mean = _mean_or_none(score_matrix[direct | direct.T])
        reverse_mean = None
        indirect_mean = _mean_or_none(score_matrix[indirect | indirect.T])
        unreachable_mean = _mean_or_none(score_matrix[unreachable & unreachable.T])
    return {
        "directionality": directionality,
        "evaluated_pairs": int(labels.size),
        "positive_edges": positives,
        "edge_prevalence": prevalence,
        "auroc": auroc,
        "auprc": auprc,
        "auprc_lift": lift,
        "precision_at_edge_count": precision_at_edge_count,
        "oracle_best_f1": oracle_best_f1,
        "true_edge_mean": true_mean,
        "reverse_direct_mean": reverse_mean,
        "reachable_indirect_mean": indirect_mean,
        "unreachable_nonedge_mean": unreachable_mean,
        "forward_minus_reverse": forward_minus_reverse,
    }

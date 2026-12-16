"""Five strict CPU wrappers, preserving the frozen protocol; no fallback."""
import io
from contextlib import redirect_stdout
from importlib.metadata import version
from time import perf_counter
import numpy as np
from .io import array_digest

BACKENDS = {'pc': ('causal-learn', '0.1.4.8'), 'lingam': ('lingam', '1.12.2'),
            'dagma': ('dagma', '1.1.1'), 'granger': ('statsmodels', '0.14.6'),
            'transfer_entropy': ('pyinform', '0.2.0')}


def validate_score(score, n, directionality):
    if score.shape != (n, n) or not np.isfinite(score).all() or np.any(np.diag(score) != 0):
        raise ValueError('score must be finite (N,N), zero diagonal')
    if directionality == 'symmetric' and not np.array_equal(score, score.T):
        raise ValueError('PC skeleton must be symmetric')


def discretize(values):
    boundaries = np.quantile(values, np.linspace(0., 1., 7))
    boundaries[0] -= 1e-12
    boundaries[-1] += 1e-12
    return (np.digitize(values, boundaries) - 1).astype(np.int32)


def execute_method(name, original):
    package, expected = BACKENDS[name]
    actual = version(package)
    if actual != expected:
        raise ValueError(f'backend version mismatch: {package} {actual} != {expected}')
    before = array_digest(original)
    x = np.array(original, dtype=float, order='C', copy=True)
    n = x.shape[1]
    metadata, arrays = {}, {}
    start = perf_counter()
    if name == 'pc':
        from causallearn.search.ConstraintBased.PC import pc
        graph = pc(x, alpha=.05, indep_test='fisherz', stable=True, verbose=False, show_progress=False).G.graph
        score = ((graph != 0) & (graph.T != 0)).astype(float)
        metadata = {'alpha': .05, 'test': 'fisherz', 'task': 'skeleton_only'}
    elif name == 'lingam':
        from lingam import DirectLiNGAM
        model = DirectLiNGAM(random_state=20260625)
        model.fit(x)
        score = abs(np.asarray(model.adjacency_matrix_)).T
        metadata = {'random_state': 20260625, 'causal_order': model.causal_order_, 'transpose_count': 1}
    elif name == 'dagma':
        from dagma.linear import DagmaLinear
        model = DagmaLinear(loss_type='l2', verbose=False)
        score = abs(model.fit(x, lambda1=.05, w_threshold=0.))
        metadata = {'loss_type': 'l2', 'lambda1': .05, 'w_threshold': 0.}
    elif name == 'granger':
        from statsmodels.tsa.stattools import grangercausalitytests
        all_lags = np.zeros((n, n, 3))
        best = np.zeros((n, n), dtype=np.int64)
        for source in range(n):
            for target in range(n):
                if source == target:
                    continue
                with redirect_stdout(io.StringIO()):
                    tests = grangercausalitytests(np.column_stack([x[:, target], x[:, source]]), maxlag=3)
                all_lags[source, target] = [tests[lag][0]['ssr_ftest'][0] for lag in range(1, 4)]
                best[source, target] = np.argmax(all_lags[source, target]) + 1
        score = all_lags.max(axis=2)
        arrays.update(lag_statistics=all_lags, best_lag=best)
        metadata = {'pairwise': True, 'maxlag': 3, 'score': 'maximum F over nested orders 1..3',
                    'best_lag_is_not_transmission_delay': True}
    else:
        from pyinform import transfer_entropy
        discrete = np.column_stack([discretize(x[:, i]) for i in range(n)])
        score = np.zeros((n, n))
        for source in range(n):
            for target in range(n):
                if source != target:
                    score[source, target] = transfer_entropy(discrete[:, source], discrete[:, target], k=1)
        metadata = {'bins': 6, 'target_history_k': 1, 'source_lag': 1, 'pairwise': True}
    runtime = perf_counter() - start
    score = np.asarray(score, dtype=float).copy()
    np.fill_diagonal(score, 0.)
    directionality = 'symmetric' if name == 'pc' else 'directed'
    validate_score(score, n, directionality)
    if array_digest(original) != before:
        raise ValueError('shared input mutated')
    arrays['score'] = score
    return arrays, {'method': name, 'backend': package, 'version': actual, 'directionality': directionality,
        'axes': ['source', 'target'], 'runtime_seconds': runtime, 'status': 'completed',
        'input_sha256': before, 'metadata': metadata}


def evaluate(score, gt, directionality):
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
    score, gt = np.asarray(score), np.asarray(gt, dtype=bool)
    validate_score(score, len(gt), directionality)
    mask = np.triu(np.ones_like(gt, dtype=bool), 1) if directionality == 'symmetric' else ~np.eye(len(gt), dtype=bool)
    labels = (gt | gt.T)[mask] if directionality == 'symmetric' else gt[mask]
    values = score[mask]
    edges = int(labels.sum())
    prevalence = float(labels.mean())
    if edges:
        ap = float(average_precision_score(labels, values))
        precision, recall, _ = precision_recall_curve(labels, values)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-30)
        p_at_e = float(labels[np.argsort(-values, kind='stable')[:edges]].mean())
        best_f1 = float(f1.max())
    else:
        ap = p_at_e = best_f1 = None
    def mean_for(m):
        return float(score[m].mean()) if np.any(m) else None
    nonreciprocal = gt & ~gt.T & ~np.eye(len(gt), dtype=bool)
    margin = float((score - score.T)[nonreciprocal].mean()) if nonreciprocal.any() and directionality == 'directed' else None
    normalized = float(((score-score.T)/(abs(score)+abs(score.T)+1e-12))[nonreciprocal].mean()) if margin is not None else None
    reach = gt.copy()
    for k in range(len(gt)):
        reach |= reach[:, k, None] & reach[None, k, :]
    off = ~np.eye(len(gt), dtype=bool)
    return {'evaluation': 'unordered_skeleton' if directionality == 'symmetric' else 'ordered_directed',
        'pairs': int(mask.sum()), 'edges': edges, 'prevalence': prevalence, 'ap': ap,
        'ap_lift': ap / prevalence if ap is not None and prevalence else None,
        'auroc': float(roc_auc_score(labels, values)) if 0 < edges < len(labels) else None,
        'precision_at_edges': p_at_e, 'oracle_best_f1': best_f1, 'oracle_uses_current_gt': True,
        'direction_margin': margin, 'normalized_direction_margin': normalized,
        'true_edge_mean': float(values[labels].mean()) if edges else None,
        'nonedge_mean': float(values[~labels].mean()) if edges < len(labels) else None,
        'reverse_nonreciprocal_mean': mean_for(nonreciprocal.T) if directionality == 'directed' else None,
        'indirect_nonedge_mean': mean_for(reach & ~gt & off) if directionality == 'directed' else None,
        'unreachable_nonedge_mean': mean_for(~reach & off) if directionality == 'directed' else None}

"""Five real fits on original deterministic fixture arrays; not an experiment grid."""
import argparse
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from neurobold_bench.methods import execute_method
from neurobold_bench.config import METHODS
from neurobold_bench.io import write_json, array_digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(19)
    source = rng.laplace(size=700)
    static = np.column_stack([source, 1.2 * source + .25 * rng.laplace(size=700), rng.laplace(size=700)])
    rng = np.random.default_rng(17)
    source = rng.laplace(size=700)
    target = np.zeros(700)
    for i in range(1, 700):
        target[i] = .85 * source[i-1] + .15 * rng.normal()
    lagged = np.column_stack([source, target, rng.normal(size=700)])
    entries = {}
    started = perf_counter()
    for method in METHODS:
        x = lagged if method in ('granger', 'transfer_entropy') else static
        arrays, info = execute_method(method, x)
        score = arrays['score']
        passed = bool(score[0, 1] > score[1, 0]) if method != 'pc' else bool(np.array_equal(score, score.T) and score[0, 1] > 0)
        entries[method] = {**info, 'passed': passed, 'forward': score[0, 1], 'reverse': score[1, 0], 'fixture_hash': array_digest(x)}
        np.savez_compressed(args.out / (method + '.npz'), fixture=x, **arrays)
    result = {'passed': all(e['passed'] for e in entries.values()), 'entries': entries,
              'science_wall_seconds': perf_counter() - started, 'fits': 5,
              'scope': 'five original direction fixtures; not standardized performance benchmark; no PC direction claim'}
    write_json(args.out / 'result.json', result)
    print(result['passed'], result['science_wall_seconds'])
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

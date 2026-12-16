"""One subprocess = one generator or one method attempt; never retry."""
import argparse
import traceback
from pathlib import Path
from time import perf_counter
import numpy as np
from .io import read_json, write_json, array_digest


def work(action, stage):
    from .environment import probe
    request = read_json(stage / 'request.json')
    started = perf_counter()
    environment = probe(request['environment'])
    if not environment['passed']:
        raise RuntimeError(environment['errors'])
    if action == 'generate':
        from .generation import generate
        from .observation import observe
        arrays, result = generate(request['config'], request['condition'], stage, request['storage'])
        result['arrays'] = {k: {'shape': list(v.shape), 'dtype': str(v.dtype), 'sha256': array_digest(v)} for k, v in arrays.items()}
        np.savez_compressed(stage / 'generation.npz', **arrays)
        if result['status'] == 'completed':
            observations = stage / 'observations'
            observations.mkdir()
            result['observation_quality'] = {}
            for noise in request['config']['noises']:
                obs = observe(arrays['bold_clean'], arrays['noise_base'], noise)
                obs.update(gt=arrays['gt'], time_s=arrays['time_s'], sampling_interval_s=np.array(request['config']['output_interval_s']))
                np.savez_compressed(observations / (noise + '.npz'), **obs)
                snr = None if noise == 'clean' else float(noise[:-2])
                result['observation_quality'][noise] = {
                    'target_snr_db': snr, 'empirical_snr_db': obs['empirical_snr_db'],
                    'snr_warning': bool(np.any(abs(obs['empirical_snr_db'] - snr) > .5)) if snr is not None else False,
                    'signal_sha256': array_digest(obs['signal']), 'standardized_sha256': array_digest(obs['standardized']),
                    'gt_sha256': array_digest(obs['gt'])}
    else:
        from .methods import execute_method, evaluate
        with np.load(request['input'], allow_pickle=False) as saved:
            x, gt = saved['standardized'], saved['gt']
            interval = float(saved['sampling_interval_s'])
        arrays, result = execute_method(request['method'], x)
        result['metrics'] = evaluate(arrays['score'], gt, result['directionality'])
        result['gt_sha256'] = array_digest(gt)
        result['sampling_interval_s'] = interval
        if 'best_lag' in arrays:
            arrays['best_order_times_sampling_s'] = arrays['best_lag'] * interval
        np.savez_compressed(stage / 'result.npz', **arrays)
        result['arrays'] = {k: {'shape': list(v.shape), 'dtype': str(v.dtype), 'sha256': array_digest(v)} for k, v in arrays.items()}
    result.update(environment=environment, worker_total_seconds=perf_counter() - started)
    write_json(stage / 'result.json', result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['generate', 'method'])
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    try:
        work(args.action, args.stage)
    except Exception as exc:
        write_json(args.stage / 'result.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
            'traceback': traceback.format_exc(), 'no_placeholder_score': True})
        raise


if __name__ == '__main__':
    main()

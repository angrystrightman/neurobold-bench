"""Saved-array identity and algebra checks only: no trajectory or method replay."""
import json
from pathlib import Path
import sys
import numpy as np
from .config import METHODS
from .io import read_json, array_digest
from .workflow import verify


def check_observation(obs, clean, base, gt, noise):
    errors = []
    if not np.array_equal(obs['gt'], gt):
        errors.append('GT mismatch')
    if not np.isfinite(obs['signal']).all() or obs['signal'].shape != clean.shape:
        return errors + ['signal finite/shape']
    if not np.array_equal(obs['signal'], clean + obs['observation_noise']):
        errors.append('signal component sum')
    if noise == 'clean' and (np.any(obs['observation_noise']) or not np.array_equal(obs['signal'], clean)):
        errors.append('clean has observation noise')
    if not np.array_equal(obs['observation_noise'], base * np.sqrt(obs['Gamma_diagonal'])):
        errors.append('noise-base scaling')
    centered_clean = clean - clean[0]
    power = np.mean((centered_clean - centered_clean.mean(0)) ** 2, axis=0)
    expected_gamma = np.zeros_like(power) if noise == 'clean' else power / 10 ** (float(noise[:-2]) / 10)
    if not np.allclose(obs['Gamma_diagonal'], expected_gamma, rtol=1e-12, atol=0):
        errors.append('SNR covariance')
    expected_z = ((obs['signal'] - obs['centering_anchor']) - obs['centering_delta']) / obs['std']
    if not np.array_equal(obs['standardized'], expected_z):
        errors.append('standardization reconstruction')
    if np.max(abs(obs['standardized'].mean(0))) >= 1e-12 or np.max(abs(obs['standardized'].std(0) - 1)) >= 1e-12:
        errors.append('standardization moments')
    return errors


def verify_saved(run):
    run = Path(run)
    result = verify(run)
    if not result['passed']:
        return result
    errors = []
    spec = read_json(run / 'grid.json')
    checked = {'observations': 0, 'scores': 0}
    for p in spec['parents']:
        folder = run / 'parents' / p['id']
        if not folder.exists():
            continue
        info = read_json(folder / 'result.json')
        if not (folder / 'generation.npz').exists():
            continue
        with np.load(folder / 'generation.npz', allow_pickle=False) as z:
            arrays = dict(z)
        for key, meta in info.get('arrays', {}).items():
            if key not in arrays or array_digest(arrays[key]) != meta['sha256']:
                errors.append(p['id'] + ': array hash ' + key)
        gt = arrays['gt']
        if not np.array_equal(gt, arrays['raw_weights'].T != 0) or np.diag(gt).any():
            errors.append(p['id'] + ': topology GT axes')
        if info['status'] != 'completed':
            continue
        cfg = spec['parameters'][p['model']]
        if arrays['bold_clean'].shape != (cfg['frames'], cfg['n']):
            errors.append(p['id'] + ': BOLD shape')
        expected_t = np.arange(cfg['frames']) * cfg['output_interval_s']
        if cfg['engine'] == 'tvb':
            expected_t += cfg['output_interval_s']
        if not np.array_equal(arrays['time_s'], expected_t):
            errors.append(p['id'] + ': retained time')
        for noise in cfg['noises']:
            c_id = p['id'] + '-' + noise
            with np.load(folder / 'observations' / (noise + '.npz'), allow_pickle=False) as saved:
                obs = dict(saved)
            errors.extend(c_id + ': ' + e for e in check_observation(obs, arrays['bold_clean'], arrays['noise_base'], gt, noise))
            checked['observations'] += 1
            for method in METHODS:
                dest = run / 'conditions' / c_id / 'methods' / method
                if not dest.exists():
                    continue
                m = read_json(dest / 'result.json')
                if m['status'] != 'completed':
                    if (dest / 'result.npz').exists():
                        errors.append(c_id + '/' + method + ': failed attempt contains published score')
                    continue
                from .methods import validate_score, evaluate
                with np.load(dest / 'result.npz', allow_pickle=False) as scored:
                    score = scored['score']
                    for key, meta in m['arrays'].items():
                        if array_digest(scored[key]) != meta['sha256']:
                            errors.append(c_id + '/' + method + ': score hash')
                validate_score(score, cfg['n'], m['directionality'])
                if m['input_sha256'] != array_digest(obs['standardized']) or m['gt_sha256'] != array_digest(gt):
                    errors.append(c_id + '/' + method + ': input/GT identity')
                recalculated = evaluate(score, gt, m['directionality'])
                for key, value in recalculated.items():
                    stored = m['metrics'].get(key)
                    if isinstance(value, float):
                        if stored is None or not np.isclose(value, stored, atol=1e-12, rtol=1e-10):
                            errors.append(c_id + '/' + method + ': metric ' + key)
                    elif value != stored:
                        errors.append(c_id + '/' + method + ': metric ' + key)
                checked['scores'] += 1
    return {**result, 'passed': not errors, 'errors': errors, 'saved_arrays_checked': checked,
            'scope': 'hashes + saved-array algebra + saved-score metric check; no generation, integration, or fitting'}


if __name__ == '__main__':
    answer = verify_saved(Path(sys.argv[1]))
    print(json.dumps(answer, indent=2))
    raise SystemExit(0 if answer['passed'] else 1)

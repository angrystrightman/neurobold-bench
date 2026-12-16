"""Budgeted orchestration and immutable checkpoints; standard library only."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
import uuid
from .config import ROOT, MODELS, METHODS, build_grid, model_config, observation_grid
from .environment import child_env, python_for, doctor
from .io import digest, read_json, write_json, seal, check_seal, publish


class Budget:
    def __init__(self, limit, spent=0., clock=time.monotonic):
        self.limit, self.spent, self.clock = limit, spent, clock
        self.start = clock()
    def used(self):
        return self.spent + self.clock() - self.start
    def can_start(self, cap):
        return self.used() + cap <= self.limit


def identity():
    paths = [ROOT / 'pyproject.toml']
    for name in ['src', 'configs', 'vendor']:
        paths += [p for p in (ROOT / name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    for name in ['plrnn', 'ou', 'tvb', 'methods']:
        paths += [ROOT / 'environments' / name / f for f in ['pyproject.toml', 'uv.lock', 'expected.json']]
    files = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}
    return {'sha256': hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), 'files': files}


def reserve_output(path, resume):
    path = Path(path)
    if resume:
        manifest = read_json(path / 'manifest.json')
        if manifest.get('finalized'):
            raise ValueError('finalized run cannot resume')
    else:
        path.mkdir(parents=True, exist_ok=False)


def _git_commit():
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def run(out, *, profile='smoke', models=MODELS, workers=2, budget_hours=2., resume=False, storage='light'):
    if workers not in (1, 2) or not (0 < budget_hours < float('inf')) or storage not in ('light', 'full'):
        raise ValueError('workers=1|2, positive finite budget, storage=light|full required')
    out = Path(out).resolve()
    parents = build_grid(profile, models)
    conditions = observation_grid(parents)
    current_identity = identity()
    environment = doctor()
    if not environment['passed']:
        raise RuntimeError(environment)
    reserve_output(out, resume)
    # flock is released by the OS after interruption, without deleting files.
    import fcntl
    with (out / 'RUN.lock').open('a') as run_lock:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another controller owns this run')
        spec = {'profile': profile, 'models': list(models), 'storage': storage, 'parents': parents, 'conditions': conditions,
                'parameters': {m: model_config(m) for m in models}}
        if resume:
            manifest = read_json(out / 'manifest.json')
            # A controller may have finalized after reserve_output's precheck.
            if manifest.get('finalized'):
                raise ValueError('finalized run cannot resume')
            if manifest['identity'] != current_identity or read_json(out / 'grid.json') != spec or manifest['producer_commit'] != _git_commit():
                raise ValueError('resume identity/grid/lock mismatch')
            # Unsealed partial tasks are never overwritten or silently rerun.
            abandoned = list((out / 'staging').glob('*')) if (out / 'staging').exists() else []
            if abandoned:
                raise RuntimeError(f'{len(abandoned)} unsealed staging checkpoints require explicit audit; preserved')
            spent = manifest['science_wall_seconds']
        else:
            spent = 0.
            manifest = {'schema': 'neurobold-bench-1.0', 'status': 'RUNNING', 'finalized': False,
                'producer_commit': _git_commit(), 'identity': current_identity, 'environment': environment,
                'created_utc': datetime.now(timezone.utc).isoformat(), 'science_wall_seconds': 0.,
                'parents': {}, 'methods': {}, 'replay_performed': False, 'attempts_per_method': 1}
            write_json(out / 'grid.json', spec)
        manifest.update(workers=workers, budget_limit_seconds=spent + budget_hours * 3600, status='RUNNING')
        budget = Budget(manifest['budget_limit_seconds'], spent)
        lock = threading.Lock()
        stop = threading.Event()
        def checkpoint(event, **fields):
            with lock:
                manifest['science_wall_seconds'] = budget.used()
                write_json(out / 'manifest.json', manifest)
                with (out / 'events.jsonl').open('a') as log:
                    log.write(json.dumps({'utc': datetime.now(timezone.utc).isoformat(), 'event': event, **fields}) + '\n')
        checkpoint('resume' if resume else 'start')

        def execute(action, request, destination, cap):
            if destination.exists():
                errors = check_seal(destination)
                if errors:
                    raise ValueError(errors)
                return read_json(destination / 'result.json')
            if stop.is_set() or not budget.can_start(cap):
                return None
            if shutil.disk_usage(out).free < 6 * 1024 ** 3:
                stop.set()
                checkpoint('disk_guard', minimum_gib=6)
                return None
            stage = out / 'staging' / uuid.uuid4().hex
            stage.mkdir(parents=True, exist_ok=False)
            write_json(stage / 'request.json', request)
            started = time.monotonic()
            command = [python_for(request['environment']), '-m', 'neurobold_bench.worker', action, str(stage)]
            process = None
            try:
                with (stage / 'worker.log').open('x') as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=child_env(), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    while process.poll() is None:
                        if time.monotonic() - started >= cap:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait()
                            # Timeout is the true attempt result, even with partial files.
                            write_json(stage / 'result.json', {'status': 'timeout', 'error': f'{action} exceeded {cap} seconds', 'partial_files_preserved': True})
                            break
                        time.sleep(.2)
                if not (stage / 'result.json').is_file():
                    write_json(stage / 'result.json', {'status': 'failed', 'error': f'worker exit {process.returncode}, no result'})
            except BaseException:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait()
                raise
            result = read_json(stage / 'result.json')
            result['subprocess_wall_seconds'] = time.monotonic() - started
            result['exit_code'] = process.returncode
            # Do not retain original absolute input paths as execution requirements.
            if action == 'method':
                request['input'] = str(Path(request['input']).relative_to(out))
                write_json(stage / 'request.json', request)
            write_json(stage / 'result.json', result)
            seal(stage)
            publish(stage, destination)
            return result

        try:
            for p in parents:
                cfg = model_config(p['model'])
                result = execute('generate', {'environment': cfg['environment'], 'condition': p,
                    'config': cfg, 'storage': storage}, out / 'parents' / p['id'], cfg['generation_timeout_s'])
                if result is None:
                    break
                manifest['parents'][p['id']] = {'status': result['status'], 'wall_seconds': result.get('subprocess_wall_seconds', 0.)}
                checkpoint('parent_terminal', parent=p['id'], status=result['status'])

            def condition_worker(c):
                parent = out / 'parents' / c['parent_id']
                if not parent.exists() or read_json(parent / 'result.json')['status'] != 'completed':
                    return
                cfg = model_config(c['model'])
                for method in METHODS:
                    dest = out / 'conditions' / c['id'] / 'methods' / method
                    result = execute('method', {'environment': 'methods', 'method': method,
                        'condition': c, 'input': str(parent / 'observations' / (c['noise'] + '.npz'))}, dest, cfg['method_timeout_s'])
                    if result is None:
                        return
                    with lock:
                        manifest['methods'][c['id'] + '/' + method] = {'status': result['status'], 'wall_seconds': result.get('subprocess_wall_seconds', 0.)}
                    checkpoint('method_terminal', condition=c['id'], method=method, status=result['status'])
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(condition_worker, c) for c in conditions]
                for future in as_completed(futures):
                    future.result()
        finally:
            checkpoint('controller_checkpoint')
        states = {}
        for c in conditions:
            parent_state = manifest['parents'].get(c['parent_id'], {}).get('status')
            fits = [manifest['methods'].get(c['id'] + '/' + m, {}).get('status') for m in METHODS]
            if parent_state is None:
                state = 'PENDING'
            elif parent_state != 'completed':
                state = 'SKIPPED_PARENT_INVALID'
            elif any(s is None for s in fits):
                state = 'PENDING'
            elif all(s == 'completed' for s in fits):
                state = 'COMPLETED'
            else:
                state = 'METHODS_INCOMPLETE'
            states[c['id']] = state
        manifest['conditions'] = states
        manifest['finalized'] = 'PENDING' not in states.values()
        manifest['status'] = ('PENDING' if not manifest['finalized'] else
            'METHODS_INCOMPLETE' if 'METHODS_INCOMPLETE' in states.values() else 'COMPLETE')
        manifest['termination_reason'] = 'disk_guard' if stop.is_set() else ('budget_guard' if not manifest['finalized'] else 'all_planned_cells_terminal')
        checkpoint('end', status=manifest['status'])
        if manifest['finalized']:
            seal(out)
        return manifest


def verify(out):
    """Read-only integrity; no simulator, replay, or backend invocation."""
    out = Path(out)
    errors = []
    counts = {'parents': 0, 'attempts': 0}
    try:
        manifest = read_json(out / 'manifest.json')
        spec = read_json(out / 'grid.json')
        if manifest.get('schema') != 'neurobold-bench-1.0':
            errors.append('unknown schema')
        if manifest.get('finalized'):
            errors += check_seal(out)
        for parent in spec['parents']:
            path = out / 'parents' / parent['id']
            if path.exists():
                errors += [str(path) + ': ' + e for e in check_seal(path)]
                counts['parents'] += 1
            elif manifest.get('finalized'):
                errors.append('missing parent: ' + parent['id'])
        for c in spec['conditions']:
            for method in METHODS:
                path = out / 'conditions' / c['id'] / 'methods' / method
                if path.exists():
                    errors += [str(path) + ': ' + e for e in check_seal(path)]
                    counts['attempts'] += 1
                elif manifest.get('conditions', {}).get(c['id']) in ('COMPLETED', 'METHODS_INCOMPLETE'):
                    errors.append('missing attempt: ' + c['id'] + '/' + method)
    except (OSError, ValueError, KeyError) as e:
        errors.append(str(e))
    return {'passed': not errors, 'errors': errors, 'counts': counts,
            'scope': 'saved-file integrity only; no new generation/replay/method fit'}

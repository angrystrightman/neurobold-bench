"""Four subprocess environments. No imports from original worktrees."""
import importlib.metadata
import os
import platform
import subprocess
import sys
from .config import ROOT
from .io import digest, read_json

THREADS = {k: '1' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']}
ENVIRONMENTS = ('plrnn', 'ou', 'tvb', 'methods')


def python_for(name):
    if name not in ENVIRONMENTS:
        raise ValueError(name)
    p = ROOT / 'environments' / name / '.venv/bin/python'
    if not p.is_file():
        raise FileNotFoundError(f'{name} environment missing; run ./bench setup')
    return str(p)


def child_env():
    return {**os.environ, **THREADS, 'PYTHONPATH': str(ROOT / 'src'),
            'MPLCONFIGDIR': str(ROOT / '.cache/matplotlib'), 'NUMBA_CACHE_DIR': str(ROOT / '.cache/numba')}


def probe(name):
    expected = read_json(ROOT / 'environments' / name / 'expected.json')
    actual, errors = {}, []
    for package, wanted in expected.items():
        try:
            found = importlib.metadata.version(package)
            actual[package] = found
            if found != wanted:
                errors.append(f'{package}: {found} != {wanted}')
        except importlib.metadata.PackageNotFoundError:
            # Platform-specific packages need not exist on Linux. Only packages
            # installed in this platform's resolution are tested below.
            continue
    import tomllib
    project = tomllib.loads((ROOT / 'environments' / name / 'pyproject.toml').read_text())
    for dep in project['project']['dependencies']:
        package = dep.split('==')[0]
        if package not in actual:
            errors.append(f'missing required package: {package}')
    if platform.python_version() != '3.11.15':
        errors.append(f'Python {platform.python_version()} != 3.11.15')
    if any(os.environ.get(k) != v for k, v in THREADS.items()):
        errors.append('thread limits not applied')
    return {'environment': name, 'python': platform.python_version(), 'packages': actual,
        'lock_sha256': digest(ROOT / 'environments' / name / 'uv.lock'),
        'threads': {k: os.environ.get(k) for k in THREADS}, 'errors': errors, 'passed': not errors}


def setup():
    install_env = {**os.environ, 'UV_PYTHON_INSTALL_DIR': os.environ.get('UV_PYTHON_INSTALL_DIR', str(ROOT / '.cache/python'))}
    for name in ENVIRONMENTS:
        subprocess.run(['uv', 'sync', '--locked', '--python', '3.11.15', '--project', str(ROOT / 'environments' / name),
                        '--cache-dir', str(ROOT / '.cache/uv')], check=True, cwd=ROOT, env=install_env)
    return doctor()


def doctor():
    import json
    results = {}
    for name in ENVIRONMENTS:
        command = [python_for(name), '-c', f'import json; from neurobold_bench.environment import probe; print(json.dumps(probe({name!r})))']
        output = subprocess.run(command, env=child_env(), cwd=ROOT, capture_output=True, text=True, check=True)
        results[name] = json.loads(output.stdout)
    return {'passed': all(r['passed'] for r in results.values()), 'environments': results}

"""Compare saved artifact and reporting outputs between two checkouts, read-only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from neurobold_bench.io import digest, read_json, write_json
from neurobold_bench.workflow import identity


def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkout', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    errors = []
    compared = []
    original = ROOT / 'runs/smoke-20261216'
    relocated = args.checkout / 'runs/smoke-20261216'
    for path in original.rglob('*'):
        if not path.is_file():
            continue
        other = relocated / path.relative_to(original)
        if not other.is_file() or digest(path) != digest(other):
            errors.append(str(path.relative_to(original)))
        compared.append(str(path.relative_to(original)))
    tables = {}
    for path in (ROOT / 'reports/smoke-20261216/tables').glob('*.csv'):
        other = args.checkout / 'reports/relocated-rebuild/tables' / path.name
        tables[path.name] = other.is_file() and digest(path) == digest(other)
        if not tables[path.name]:
            errors.append('table: ' + path.name)
    for name in ['relocated-setup.json', 'relocated-verification.json']:
        if not read_json(ROOT / 'verification/local' / name)['passed']:
            errors.append(name)
    code = 'import sys,json;sys.path.insert(0,"src");from neurobold_bench.workflow import identity;print(json.dumps(identity()))'
    other_identity = json.loads(subprocess.check_output(['python3', '-c', code], cwd=args.checkout, text=True))
    if identity() != other_identity:
        errors.append('runtime identity')
    record = {'passed': not errors, 'errors': errors, 'artifact_files_exact': len(compared),
        'rebuilt_tables_exact': tables,
        'checkout_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=args.checkout, text=True).strip(),
        'runtime_identity_sha256': identity()['sha256'],
        'setup': 'actual ./bench setup with new four virtual environments; existing public-package uv download cache reused via symlink',
        'scope': 'same-host clean-checkout setup + saved-data relocation/verify/report only; no new scientific generation or fit; no PNG byte-equality claim'}
    write_json(args.out, record)
    print(json.dumps(record, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

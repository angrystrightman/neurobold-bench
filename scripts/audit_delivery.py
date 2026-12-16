"""Read-only source protection, portable links and checkout audit."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from neurobold_bench.io import read_json, write_json, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--check-originals', action='store_true', help='Maintainer only; relocated users should omit')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    inventory = read_json(ROOT / 'provenance/sources.json')
    errors = []
    for item in inventory['copied_files']:
        path = ROOT / item['destination']
        if not path.is_file() or digest(path) != item['sha256']:
            errors.append('frozen source: ' + item['destination'])
    checked_originals = 0
    if args.check_originals:
        for item in inventory['protected_inputs'] + inventory['copied_files']:
            path = Path(item['source'])
            if not path.is_file() or digest(path) != item['sha256']:
                errors.append('original source changed: ' + item['source'])
            checked_originals += 1
    tracked = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    if any(Path(name).name.lower() == 'agents.md' for name in tracked):
        errors.append('forbidden instruction filename')
    link_count = 0
    # Only new public documentation, not unchanged third-party docstrings.
    docs = [ROOT / 'README.md', ROOT / 'COWORKER_GUIDE.md'] + list((ROOT / 'docs').rglob('*.md')) + list((ROOT / 'reports').rglob('*.md'))
    for doc in docs:
        text = re.sub(r'```.*?```', '', doc.read_text(), flags=re.S)
        for target in re.findall(r'\]\(([^)]+)\)', text):
            if target.startswith(('http:', 'https:', '#', 'mailto:')):
                continue
            file_part = unquote(target.split('#')[0].strip('<>'))
            if not (doc.parent / file_part).is_file():
                errors.append(f'broken link: {doc.relative_to(ROOT)} -> {target}')
            link_count += 1
    result = {'passed': not errors, 'errors': errors, 'frozen_copies_checked': len(inventory['copied_files']),
        'original_inputs_checked': checked_originals, 'local_document_links_checked': link_count,
        'scope': 'listed source inputs/copies; not a claim of rehashing every historical artifact'}
    write_json(args.out, result)
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

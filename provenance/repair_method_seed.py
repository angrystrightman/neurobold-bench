"""Maintainer-only fix for an incomplete dependency seed; no experiment code."""
from pathlib import Path
import shutil
import tomllib

root = Path(__file__).resolve().parents[1]
original = root / 'provenance/original-locks/methods.lock'
target = root / 'environments/methods/uv.lock'
backup = root / 'verification/local/incomplete-method-lock.txt'
if backup.exists():
    raise FileExistsError(backup)
shutil.copyfile(target, backup)
chunks = original.read_text().split('[[package]]')
blocks = []
for chunk in chunks[1:]:
    p = tomllib.loads('[[package]]' + chunk)['package'][0]
    if 'editable' not in p['source'] and 'virtual' not in p['source']:
        blocks.append('[[package]]' + chunk)
target.write_text(chunks[0] + ''.join(blocks))

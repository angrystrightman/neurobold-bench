"""Check saved report values and make inspection sheets; no scientific execution."""
import argparse
import csv
import json
from pathlib import Path
import sys
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from neurobold_bench.io import digest, read_json, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('report', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    errors = []
    records = list(csv.DictReader((args.report / 'tables/metrics.csv').open()))
    keys = [(r['id'], r['method']) for r in records]
    if len(set(keys)) != len(keys):
        errors.append('duplicate metric key')
    for r in records:
        if not r['source']:
            continue
        original = args.run / r['source']
        data = read_json(original)
        if r['source_sha256'] != digest(original):
            errors.append(r['id'] + ': source hash')
        for field, value in data.get('metrics', {}).items():
            if value is None:
                correct = r[field] == ''
            elif isinstance(value, bool):
                correct = r[field] == str(value)
            elif isinstance(value, (float, int)):
                correct = float(r[field]) == value
            else:
                correct = r[field] == str(value)
            if not correct:
                errors.append(r['id'] + ': ' + field)
    lookup = {(r['parent_id'], r['method'], r['noise']): r for r in records}
    pairs = list(csv.DictReader((args.report / 'tables/paired_noise.csv').open()))
    for r in pairs:
        clean = lookup[(r['parent_id'], r['method'], 'clean')]
        noisy = lookup[(r['parent_id'], r['method'], r['noise'])]
        if clean['gt_sha256'] != noisy['gt_sha256']:
            errors.append(r['id'] + ': paired GT')
        if float(r['delta_ap_noisy_minus_clean']) != float(noisy['ap']) - float(clean['ap']):
            errors.append(r['id'] + ': paired delta')
    figure_records = []
    # Sheets are previews only; reviewers inspect original full-size PNGs too.
    for family in ('noise', 'signal'):
        paths = sorted((args.report / 'figures').glob(family + '-*.png'))
        sheet = Image.new('RGB', (1400, 500 * ((len(paths)+1)//2)), 'white')
        for index, path in enumerate(paths):
            with Image.open(path) as im:
                image = im.convert('RGB')
                figure_records.append({'file': path.name, 'size': list(image.size), 'sha256': digest(path)})
                if min(image.size) < 700 or not path.with_suffix('.svg').exists():
                    errors.append(path.name + ': insufficient resolution or no SVG')
                thumb = image.copy()
                thumb.thumbnail((690, 470))
                sheet.paste(thumb, ((index%2)*700, (index//2)*500+25))
                ImageDraw.Draw(sheet).text(((index%2)*700+8, (index//2)*500+5), path.name, fill='black')
                ImageOps.grayscale(image).save(args.out / (path.stem + '-gray.png'))
        sheet.save(args.out / (family + '-contact.png'))
    result = {'passed': not errors, 'errors': errors, 'metric_rows': len(records),
              'paired_rows': len(pairs), 'figures': figure_records,
              'scope': 'exact CSV/source value and pairing checks; image size and inspection sheets, not automatic visual approval'}
    write_json(args.out / 'audit.json', result)
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

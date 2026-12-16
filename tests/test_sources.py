import json
import hashlib
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]

class SourcesTests(unittest.TestCase):
    def test_frozen_inventory_bytes(self):
        path=ROOT/'provenance/sources.json'
        self.assertTrue(path.exists(), 'source inventory missing')
        data=json.loads(path.read_text())
        self.assertGreater(len(data['copied_files']),20)
        for record in data['copied_files']:
            p=ROOT/record['destination']
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),record['sha256'])

    def test_four_environment_manifests_exist(self):
        for name in ('plrnn','ou','tvb','methods'):
            self.assertTrue((ROOT/'environments'/name/'pyproject.toml').is_file(), 'missing isolated manifest '+name)

if __name__=='__main__': unittest.main()

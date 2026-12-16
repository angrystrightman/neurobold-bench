import tempfile
import unittest
from pathlib import Path
from neurobold_bench.config import build_grid, observation_grid
from neurobold_bench.io import write_json
from neurobold_bench.reporting import extract_tables, paired_rows


class ReportingTests(unittest.TestCase):
    def test_all_conditions_and_missing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parents = build_grid('smoke', ['plrnn'])
            obs = observation_grid(parents)
            write_json(root / 'grid.json', {'parents': parents, 'conditions': obs})
            write_json(root / 'manifest.json', {'conditions': {c['id']: 'PENDING' for c in obs}})
            tables = extract_tables(root)
            self.assertEqual(len(tables['conditions']), 4)
            self.assertEqual(len(tables['metrics']), 20)
            self.assertEqual(tables['runtime'], [])
            self.assertTrue(all(r.get('ap') is None for r in tables['metrics']))

    def test_pair_by_parent_not_difference_of_group_means(self):
        common = {'parent_id': 'p', 'method': 'granger', 'status': 'completed', 'gt_sha256': 'g'}
        rows = [{**common, 'noise': 'clean', 'ap': .2}, {**common, 'noise': '10db', 'ap': .3}]
        paired = paired_rows(rows)
        self.assertAlmostEqual(paired[0]['delta_ap_noisy_minus_clean'], .1)
        rows[1]['gt_sha256'] = 'bad'
        with self.assertRaises(ValueError):
            paired_rows(rows)


if __name__ == '__main__':
    unittest.main()

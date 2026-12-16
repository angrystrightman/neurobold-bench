import unittest
import numpy as np
from neurobold_bench.methods import evaluate, validate_score, discretize


class MetricTests(unittest.TestCase):
    def test_ap_and_pair_denominators(self):
        gt = np.zeros((3, 3), dtype=bool)
        gt[0, 1] = gt[1, 2] = True
        score = gt.astype(float)
        m = evaluate(score, gt, 'directed')
        self.assertEqual(m['pairs'], 6)
        self.assertEqual(m['ap'], 1)
        self.assertEqual(m['ap_lift'], 3)
        self.assertEqual(m['direction_margin'], 1)
        symmetric = np.maximum(score, score.T)
        m = evaluate(symmetric, gt, 'symmetric')
        self.assertEqual(m['pairs'], 3)
        self.assertEqual(m['ap'], 1)
        self.assertIsNone(m['direction_margin'])

    def test_reciprocal_excluded_and_score_validation(self):
        gt = np.array([[0, 1], [1, 0]], dtype=bool)
        m = evaluate(gt.astype(float), gt, 'directed')
        self.assertIsNone(m['direction_margin'])
        self.assertIsNone(m['auroc'])
        for a in [np.ones((2, 3)), np.full((2, 2), np.nan), np.eye(2)]:
            with self.assertRaises(ValueError):
                validate_score(a, 2, 'directed')

    def test_bins(self):
        bins = discretize(np.arange(1200.))
        self.assertEqual(set(bins), set(range(6)))


if __name__ == '__main__':
    unittest.main()

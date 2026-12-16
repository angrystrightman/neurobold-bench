import tempfile
import unittest
from pathlib import Path
import numpy as np
from neurobold_bench.io import write_json
from neurobold_bench.observation import observe
from neurobold_bench.verification import check_observation


class VerificationTests(unittest.TestCase):
    def test_observation_reconstruction_and_corruption(self):
        rng = np.random.default_rng(4)
        clean, base = rng.normal(size=(1200, 3)), rng.normal(size=(1200, 3))
        gt = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=bool)
        obs = {**observe(clean, base, '10db'), 'gt': gt}
        self.assertEqual(check_observation(obs, clean, base, gt, '10db'), [])
        obs['signal'][0, 0] += 1
        self.assertTrue(check_observation(obs, clean, base, gt, '10db'))


if __name__ == '__main__':
    unittest.main()

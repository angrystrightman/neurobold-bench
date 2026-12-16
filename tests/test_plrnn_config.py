import unittest
import numpy as np
from neurobold_bench.config import model_config, build_grid
from neurobold_bench.generation import configure_plrnn


class PlrnnContract(unittest.TestCase):
    def test_configuration_without_simulation(self):
        p = build_grid('smoke', ['plrnn'])[0]
        config, arrays, meta = configure_plrnn(model_config('plrnn'), p)
        self.assertEqual(config.simulation.burn_in, 20)
        self.assertEqual(config.simulation.steps, 1200)
        self.assertEqual(config.observation.nuisance.shape, (1, 1220, 0))
        np.testing.assert_array_equal(config.observation.B, np.eye(20))
        self.assertTrue(np.all(config.observation.Gamma == 0))
        self.assertTrue(np.all(np.diag(config.dynamics.Sigma) == .04))
        np.testing.assert_array_equal(arrays['gt'], config.dynamics.W.T != 0)


if __name__ == '__main__':
    unittest.main()

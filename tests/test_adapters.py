import unittest
import numpy as np
from neurobold_bench.config import model_config, build_grid
from neurobold_bench.generation import topology_data, configure_tvb


class AdapterTests(unittest.TestCase):
    def test_topology_identity_and_delay(self):
        p = build_grid('smoke', ['generic2d'])[0]
        a, meta = topology_data(p)
        np.testing.assert_array_equal(a['gt'], a['raw_weights'].T != 0)
        self.assertEqual(a['gt'].sum(), 16)  # four disconnected five-node chains
        self.assertAlmostEqual(a['weights'][a['weights'] != 0].mean(), 1)
        self.assertFalse(np.any(np.diag(a['gt'])))
        self.assertEqual(len(meta['node_order']), 20)

    def test_native_monitor_configuration_without_integration(self):
        for name in ['generic2d', 'rww', 'rww_ei', 'wilson_cowan']:
            p = build_grid('smoke', [name])[0]
            sim, arrays, info = configure_tvb(model_config(name), p)
            self.assertEqual(sim.current_step, 0)
            self.assertEqual(len(sim.monitors), 1)
            self.assertEqual(type(sim.monitors[0]).__name__, 'Bold')
            self.assertEqual((sim.monitors[0]._interim_istep, sim.monitors[0].istep), (2, 250))
            self.assertEqual(sim.model.variables_of_interest, [model_config(name)['bold_drive']])
            np.testing.assert_array_equal(sim.connectivity.weights, arrays['weights'])
            self.assertEqual(set(arrays['actual_delays_ms'][arrays['gt'].T]), {4., 10., 16.})
            self.assertTrue(np.isfinite(arrays['initial_history']).all())
            self.assertEqual(info['seed_map']['process'], info['seed_map']['process'])


if __name__ == '__main__':
    unittest.main()

"""Synthetic I/O harness: does not call TVB integration or generate a trajectory."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import h5py
import numpy as np
from neurobold_bench.config import model_config
from neurobold_bench.generation import generate_tvb


class StorageTests(unittest.TestCase):
    def test_full_storage_with_artificial_monitor_inputs(self):
        self._check_storage(4, 1000)

    def test_partial_chunk_with_artificial_monitor_inputs(self):
        self._check_storage(1, 250)

    def _check_storage(self, frames, steps):
        cfg = model_config('generic2d')
        cfg.update(frames=frames, burn_s=0.)
        class Harness:
            def __init__(self):
                self.monitors = [SimpleNamespace(_stock=np.zeros((5000, 1, 2, 1)), _stock_steps=5000, istep=250)]
                self.integrator = SimpleNamespace(noise=SimpleNamespace(generate=lambda shape: np.zeros(shape)),
                                                 integration_bound_and_clamp=lambda state: None)
                self.previous = np.zeros(2)
            def _loop_monitor_output(self, step, state, coupling):
                if step % 2 == 0:
                    self.monitors[0]._stock[(step//2 % 5000)-1, 0, :, 0] = (self.previous + state[0, :, 0])/2
                self.previous = state[0, :, 0].copy()
                return [(step*2., state[:1].copy()) if step % 250 == 0 else None]
            def __call__(self, n_steps):
                for step in range(1, n_steps+1):
                    self.integrator.noise.generate((2, 2, 1))
                    state = np.full((2, 2, 1), step/1000.)
                    self.integrator.integration_bound_and_clamp(state)
                    yield self._loop_monitor_output(step, state, None)
        with tempfile.TemporaryDirectory() as tmp, patch('neurobold_bench.generation.configure_tvb', return_value=(Harness(), {}, {})):
            arrays, info = generate_tvb(cfg, {'n': 2}, Path(tmp), 'full')
            self.assertEqual(info['status'], 'completed')
            self.assertEqual(info['steps'], steps)
            self.assertEqual(info['noise_draws'], steps)
            self.assertLess(info['mean_check_max_error'], 1e-12)
            with h5py.File(Path(tmp)/'full_state.h5') as h:
                self.assertEqual(h['states'].shape, (steps, 2, 2))
                self.assertEqual(h.attrs['completed_steps'], steps)
                np.testing.assert_array_equal(h['states'][-1], np.full((2, 2), steps / 1000.))


if __name__ == '__main__':
    unittest.main()

"""Wrong periods, parent reuse and frozen grid expansion must be caught."""
import importlib.util
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


class ConfigTests(unittest.TestCase):
    def api(self):
        self.assertTrue((ROOT/'src/neurobold_bench/config.py').is_file(), 'configuration implementation missing')
        from neurobold_bench import config
        return config

    def test_full_and_smoke_counts(self):
        c = self.api()
        full = c.build_grid('grid', list(c.MODELS))
        smoke = c.build_grid('smoke', list(c.MODELS))
        self.assertEqual(len(full), 900)
        self.assertEqual(len({x['id'] for x in full}), 900)
        self.assertEqual(len(smoke), 6)
        self.assertTrue(all(x['topology']=='S2_chain_amplify' and x['seed']==20260625 for x in smoke))
        self.assertEqual(len(c.observation_grid(full)), 3600)
        self.assertEqual(len(c.observation_grid(smoke))*5, 120)

    def test_time_contracts(self):
        c = self.api()
        expected = {'plrnn': (1220,1219,3600.,3.), 'ou': (1260,1259,1200.,1.),
                    'generic2d': (1320,330000,600.,.5), 'rww': (1320,330000,600.,.5),
                    'rww_ei': (1320,330000,600.,.5), 'wilson_cowan': (1320,330000,600.,.5)}
        for model, values in expected.items():
            cfg = c.model_config(model)
            t = c.timing(cfg)
            self.assertEqual(cfg['burn_s'], 60.)
            self.assertEqual(cfg['frames'], 1200)
            self.assertEqual((t['full_frames'],t['updates'],t['analysis_s'],t['output_interval_s']), values)

    def test_reject_unknown_model_and_duplicate_selection(self):
        c = self.api()
        for names in [['unknown'], ['plrnn','plrnn'], []]:
            with self.assertRaises(ValueError): c.build_grid('smoke', names)

    def test_coupling_is_model_specific(self):
        c = self.api()
        for model, expected in [('plrnn',[.5,1.,1.5]),('ou',[.1,.2,.3]),('rww',[.1,.3,.6])]:
            parents=c.build_grid('grid',[model])
            self.assertEqual(sorted({x['coupling'] for x in parents}),expected)

if __name__ == '__main__': unittest.main()

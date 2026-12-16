import tempfile
import unittest
from pathlib import Path
import numpy as np

from neurobold_bench.observation import observe, standardize
from neurobold_bench.io import seal, check_seal, publish, write_json


class ObservationTests(unittest.TestCase):
    def test_pairing_and_translation(self):
        rng = np.random.default_rng(33)
        clean = 10000 + rng.normal(size=(1200, 3)) * 1e-5
        base = rng.normal(size=clean.shape)
        a, b = observe(clean, base, "20db"), observe(clean, base, "10db")
        np.testing.assert_allclose(b["observation_noise"], a["observation_noise"] * np.sqrt(10))
        np.testing.assert_array_equal(observe(clean, base, "clean")["signal"], clean)
        np.testing.assert_array_equal(a["signal"], clean + a["observation_noise"])
        self.assertLess(np.max(abs(a["standardized"].mean(0))), 1e-12)
        self.assertLess(np.max(abs(a["standardized"].std(0) - 1)), 1e-12)
        self.assertLess(np.max(abs(a["empirical_snr_db"] - 20)), .5)

    def test_bad_input(self):
        for x in [np.ones((10, 3)), np.full((10, 3), np.nan), np.ones(5)]:
            with self.assertRaises(ValueError):
                standardize(x)


class SealTests(unittest.TestCase):
    def test_tamper_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "stage"
            stage.mkdir()
            write_json(stage / "a.json", {"answer": 42})
            seal(stage)
            self.assertEqual(check_seal(stage), [])
            dest = root / "published"
            publish(stage, dest)
            with self.assertRaises(FileExistsError):
                publish(dest, dest)
            write_json(dest / "a.json", {"answer": 43})
            self.assertTrue(check_seal(dest))
            write_json(dest / "SEAL.json", {"../outside": {"sha256": "x", "bytes": 0}})
            self.assertTrue(check_seal(dest))


if __name__ == "__main__":
    unittest.main()

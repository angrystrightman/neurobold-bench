import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from neurobold_bench.workflow import Budget, reserve_output, identity, verify, run
from neurobold_bench.io import write_json, read_json


class WorkflowTests(unittest.TestCase):
    def test_budget_reservation_without_double_count(self):
        now = [100.]
        b = Budget(20., 3., clock=lambda: now[0])
        self.assertTrue(b.can_start(17.))
        now[0] += 5
        self.assertEqual(b.used(), 8.)
        self.assertFalse(b.can_start(13.))

    def test_no_overwrite_and_finalized_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'run'
            reserve_output(root, False)
            with self.assertRaises(FileExistsError):
                reserve_output(root, False)
            write_json(root / 'manifest.json', {'finalized': True})
            with self.assertRaises(ValueError):
                reserve_output(root, True)

    def test_identity_and_empty_integrity_failure(self):
        self.assertEqual(identity(), identity())
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(verify(Path(tmp))['passed'])

    def test_checkpoint_resume_preserves_terminal_parent_without_retry(self):
        class FakeInvalidGenerator:
            calls = 0
            returncode = 0
            def __init__(self, command, **kwargs):
                self.__class__.calls += 1
                stage = Path(command[-1])
                write_json(stage / 'result.json', {'status': 'invalid', 'error': 'unit-test fixture, not a simulation'})
            def poll(self):
                return 0
        with tempfile.TemporaryDirectory() as tmp, patch('neurobold_bench.workflow.doctor', return_value={'passed': True}):
            root = Path(tmp) / 'run'
            pending = run(root, models=['plrnn'], workers=1, budget_hours=1e-8)
            self.assertFalse(pending['finalized'])
            self.assertEqual(pending['status'], 'PENDING')
            with patch('neurobold_bench.workflow.subprocess.Popen', FakeInvalidGenerator), patch('neurobold_bench.workflow._git_commit', return_value=pending['producer_commit']):
                result = run(root, models=['plrnn'], workers=2, budget_hours=1, resume=True)
            self.assertTrue(result['finalized'])
            self.assertEqual(set(result['conditions'].values()), {'SKIPPED_PARENT_INVALID'})
            self.assertEqual(FakeInvalidGenerator.calls, 1)
            self.assertEqual(result['methods'], {})
            self.assertTrue(verify(root)['passed'])
            with self.assertRaises(ValueError):
                run(root, models=['plrnn'], budget_hours=1, resume=True)

    def test_recheck_finalized_after_acquiring_lock(self):
        import neurobold_bench.workflow as workflow
        with tempfile.TemporaryDirectory() as tmp, patch('neurobold_bench.workflow.doctor', return_value={'passed': True}):
            root = Path(tmp) / 'run'
            run(root, models=['plrnn'], budget_hours=1e-8)
            reserve = workflow.reserve_output
            def finalize_between_precheck_and_lock(path, resume):
                reserve(path, resume)
                m = read_json(path / 'manifest.json')
                m['finalized'] = True
                write_json(path / 'manifest.json', m)
            with patch('neurobold_bench.workflow.reserve_output', finalize_between_precheck_and_lock):
                with self.assertRaises(ValueError):
                    run(root, models=['plrnn'], budget_hours=1e-8, resume=True)


if __name__ == '__main__':
    unittest.main()

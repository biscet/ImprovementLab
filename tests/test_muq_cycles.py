"""Small deterministic tests for reloading the best adapter across cycles."""
import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'torch')), 'Needs NumPy and torch')
class MuQCyclesTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch
        from scripts import muq_cycles as runner
        from scripts.muq_data import IDENTITY
        from scripts.muq_train import _export

        self.runner = runner
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.args = argparse.Namespace(banks=root, from_adapter=root/'initial.npz', run_dir=root/'cycles',
                                       seconds=120, seed=42, device='cpu', resume=False)
        x = np.eye(12, 512, dtype='float32')
        for split in ('train', 'validation'):
            names = np.array([split + str(i) for i in range(len(x))])
            np.savez(root/(split + '.npz'), **IDENTITY, split=split, audio=x, audio_ids=names,
                     text=x[:1], target_ids=names[1:2], auxiliary_text=x[2:4],
                     auxiliary_indices=np.array([[0, 1, 1], [2, 3, 4]]))
        t, v = runner.read_banks(root, 'cpu')
        self.provenance = dict(train_sha256=t.sha256, validation_sha256=v.sha256)
        self.down = torch.eye(512, 2)
        self.zero = torch.zeros(2, 512)
        self.val = v
        _export(self.args.from_adapter, (self.down, self.zero), 500, self.provenance)

    def test_strategies_and_checkpoint_chaining(self):
        import torch
        from scripts.muq_train import _export
        from scripts.coach_core.files import atomic_json, digest
        seen = []

        def fake(options):
            folder = options.run_dir
            folder.mkdir()
            seen.append(options.start_sha256)
            down, up, _ = self.runner._read_adapter(options.start_adapter)
            origin = self.runner.evaluate(self.val, (down, up))
            # Promote a new winner in cycle 2. Later attempts all regress.
            worse = self.zero.clone()
            worse[0, 1] = -2
            improved = self.zero.clone()
            improved[0, 1] = 2
            chosen = improved if len(seen) == 2 else up
            selected_step = 12 if len(seen) == 2 else 0
            candidate = improved if len(seen) == 2 else worse
            perf = self.runner.evaluate(self.val, (down, chosen))
            other = self.runner.evaluate(self.val, (down, candidate))
            _export(folder/'best.npz', (down, chosen), selected_step, self.provenance)
            row = dict(status='complete', elapsed_seconds=120.01, step=30, baseline=origin, validation=other,
                       best=perf, best_step=selected_step, best_trained=other, best_trained_step=12)
            atomic_json(folder/'recipe.json', dict(start_sha256=seen[-1], policy=options.policy))
            atomic_json(folder/'status.json', row)
            return row

        with patch.object(self.runner, 'train', side_effect=fake):
            r = self.runner.cycles(self.args)
        self.assertEqual(len(seen), 10)
        self.assertEqual(len({row['strategy'] for row in r['cycles']}), 10)
        self.assertEqual([x['cycle'] for x in r['cycles'] if x['promoted']], [2])
        self.assertEqual(seen[:2], [digest(self.args.from_adapter)] * 2)
        self.assertEqual(seen[2:], [digest(self.args.run_dir/'best.npz')] * 8)
        self.assertEqual((r['best_cycle'], r['best_step']), (2, 12))
        self.args.resume = True
        with patch.object(self.runner, 'train', side_effect=AssertionError):
            same = self.runner.cycles(self.args)
            self.assertEqual(same['cycles'], r['cycles'])
        self.args.seconds = 300
        with self.assertRaisesRegex(ValueError, 'Changed cycle'):
            self.runner.cycles(self.args)

    def test_mismatched_bank_and_duration(self):
        from scripts.muq_train import _export
        self.args.seconds = 0
        with self.assertRaisesRegex(ValueError, 'positive'):
            self.runner.cycles(self.args)
        self.args.seconds = 120
        self.provenance['train_sha256'] = '8' * 64
        _export(self.args.from_adapter, (self.down, self.zero), 500, self.provenance)
        with self.assertRaisesRegex(ValueError, 'bank hashes'):
            self.runner.cycles(self.args)

    def test_each_policy_has_finite_gradients(self):
        import torch
        from scripts.muq_train import _labels, _objective
        bank, _ = self.runner.read_banks(self.root, 'cpu')
        tags = _labels(bank)
        for policy in self.runner.STRATEGIES:
            down = self.down.clone().requires_grad_(not policy.get('freeze_down', False))
            up = self.zero.clone().requires_grad_()
            loss = _objective(bank, tags, (down, up), policy=policy, parent=(self.down, self.zero))
            loss.backward()
            self.assertTrue(torch.isfinite(up.grad).all())
            self.assertEqual(down.grad is None, policy.get('freeze_down', False))

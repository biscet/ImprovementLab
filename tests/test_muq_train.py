"""Adapter selection, expiry and recovery with synthetic in-memory-sized banks."""

import argparse
import importlib.util
import json
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'torch')), 'Needs NumPy and torch')
class MuQTrainingTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch
        from scripts.muq_data import IDENTITY
        from scripts import muq_train as trainer

        self.trainer = trainer
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = argparse.Namespace(banks=self.root, run_dir=self.root / 'run',
                                       seed=31, rank=4, seconds=100, eval_seconds=20, accumulation=2,
                                       save_seconds=30, learning_rate=.001, resume=False, device='cpu')
        self.rows = {}
        rng = np.random.default_rng(42)
        for split in ('train', 'validation'):
            audio = rng.normal(size=(12, 512)).astype('float32')
            ids = np.asarray([f'{split}-{i}' for i in range(len(audio))])
            row = dict(IDENTITY, split=split, audio=audio, audio_ids=ids,
                       text=audio[:4].copy(), target_ids=ids[:4].copy())
            if split == 'train':
                row.update(auxiliary_text=audio[4:6].copy(), auxiliary_indices=np.array([[0, 0, 1], [4, 5, 6]]))
            self.rows[split] = row
            np.savez(self.root / f'{split}.npz', **row)
        # Any attempt to read test during training would fail.
        (self.root / 'test.npz').write_bytes(b'held out')
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_multi_positive_targets_and_identity(self):
        import torch
        train, val = self.trainer.read_banks(self.root, 'cpu')
        labels = self.trainer._labels(train)
        self.assertEqual(labels[0, 4:6].tolist(), [.5, .5])
        self.assertEqual(labels[1, 6], 1)
        down = torch.randn(512, 4)
        scores = self.trainer.evaluate(val, (down, torch.zeros(4, 512)))
        self.assertEqual(scores['hits_at_1'], 4)
        self.assertEqual(scores['mrr'], 1.)

    def test_wrong_input_rejected(self):
        import numpy as np
        for changes in (dict(split='test'), dict(revision='other'),
                        dict(audio=np.zeros((12, 512), dtype='float32')),
                        dict(target_ids=np.array(['absent'] * 4))):
            np.savez(self.root / 'validation.npz', **{**self.rows['validation'], **changes})
            with self.assertRaises(ValueError):
                self.trainer.train(self.args)
        np.savez(self.root / 'validation.npz', **{**self.rows['train'], 'split': 'validation'})
        with self.assertRaisesRegex(ValueError, 'share audio'):
            self.trainer.train(self.args)

    def test_signal_checkpoint_resume_and_expiry(self):
        import numpy as np
        import torch
        root = self.args.run_dir
        objective = self.trainer._objective

        def stop(*args):
            signal.raise_signal(signal.SIGTERM)
            return objective(*args)

        with patch.object(self.trainer, '_objective', stop):
            paused = self.trainer.train(self.args)
        self.assertEqual((paused['status'], paused['step']), ('paused', 1))
        self.assertEqual(paused['best_step'], 0)
        with np.load(root / 'last.npz', allow_pickle=False) as last:
            self.assertGreater(np.linalg.norm(last['up']), 0)
        with np.load(root / 'best.npz', allow_pickle=False) as best:
            self.assertEqual(np.linalg.norm(best['up']), 0)
        with np.load(root / 'best-trained.npz', allow_pickle=False) as trained:
            self.assertEqual(trained['step'].item(), 1)
            self.assertGreater(np.linalg.norm(trained['up']), 0)
        with self.assertRaises(FileExistsError):
            self.trainer.train(self.args)
        self.args.resume = True
        self.args.seed += 1
        with self.assertRaisesRegex(ValueError, 'Changed'):
            self.trainer.train(self.args)
        self.args.seed -= 1
        # Simulate the last fraction of a second without waiting for the budget.
        state = torch.load(root / 'checkpoint.pt', weights_only=True)
        state['elapsed'] = self.args.seconds - 1e-6
        torch.save(state, root / 'checkpoint.pt')
        complete = self.trainer.train(self.args)
        self.assertEqual((complete['status'], complete['step']), ('complete', 2))
        self.assertEqual(json.loads((root / 'status.json').read_text())['best_step'], 0)
        with self.assertRaisesRegex(ValueError, 'consumed'):
            self.trainer.train(self.args)

    def test_nonfinite_export_preserves_previous_adapter(self):
        import torch
        path = self.root / 'best.npz'
        path.write_bytes(b'previous')
        for value in (float('nan'), float('inf')):
            factors = (torch.ones(512, 1), torch.full((1, 512), value))
            with self.assertRaisesRegex(ValueError, 'Non-finite'):
                self.trainer._export(path, factors, 1, {})
            self.assertEqual(path.read_bytes(), b'previous')

    def test_invalid_budget(self):
        self.args.seconds = 0
        with self.assertRaises(ValueError):
            self.trainer.train(self.args)

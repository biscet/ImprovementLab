"""Small CPU fixtures for the MuQ spectral presets and their adapter exports."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.coach_core.files import digest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'torch')), 'Needs NumPy and torch')
class MuQSpectralTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from scripts import muq_spectral
        from scripts.muq_data import IDENTITY

        self.lab = muq_spectral
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(banks=self.root, run_dir=self.root / 'run', preset='ridge16')
        rng = np.random.default_rng(42)
        self.rows = {}
        for split in ('train', 'validation'):
            audio = rng.normal(size=(24, 512)).astype('float32')
            ids = np.asarray([f'private-{split}-{i}' for i in range(len(audio))])
            row = dict(IDENTITY, split=split, audio=audio, audio_ids=ids,
                       text=rng.normal(size=(20, 512)).astype('float32'),
                       target_ids=ids[np.arange(20) % 17])
            if split == 'train':
                row.update(auxiliary_text=audio[20:22], auxiliary_indices=np.array([[0, 1], [20, 21]]))
            self.rows[split] = row
            np.savez(self.root / f'{split}.npz', **row)

    def test_compact_fit_matches_explicit_ridge_and_pca(self):
        import numpy as np

        rng = np.random.default_rng(72)

        def rows(n):
            matrix = rng.normal(size=(n, 8))
            return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

        x, gallery = rows(12), rows(15)
        y = gallery[:len(x)]
        down, up, stats = self.lab.fit(x, gallery, y, 5., 4)
        weights = np.exp(10 * (x @ gallery.T))
        weights /= weights.sum(axis=1, keepdims=True)
        rhs = 2 * x.T @ (y - weights @ gallery)
        matrix = np.linalg.solve(x.T @ x + 5 * np.eye(8), rhs)
        u, s, v = np.linalg.svd(matrix)
        ridge = (u[:, :4] * s[:4]) @ v[:4]
        eig, axes = np.linalg.eigh(np.cov((y - x).T))
        correction = np.eye(8) - .25 * np.outer(axes[:, -1], axes[:, -1])
        np.testing.assert_allclose(np.eye(8) + down @ up, (np.eye(8) + ridge) @ correction, atol=1e-12)
        self.assertAlmostEqual(stats['ridge_energy'], (s[:4] ** 2).sum() / (s ** 2).sum())
        self.assertAlmostEqual(stats['mismatch_pc1'], eig[-1] / eig.sum())

    def test_constant_gap_has_no_arbitrary_pca_direction(self):
        import numpy as np

        one = np.eye(1, 8)
        down, up, stats = self.lab.fit(one, one, one, 5., 4)
        self.assertEqual(down.shape, (8, 5))
        self.assertEqual(up.shape, (5, 8))
        np.testing.assert_array_equal(down @ up, np.zeros((8, 8)))
        self.assertEqual(stats, {'ridge_energy': 0., 'mismatch_pc1': 0.})

    def test_both_presets_export_checked_banks_and_replay(self):
        from scripts.muq_merge import _read_adapter

        for preset, rank in (('ridge16', 17), ('ridge4', 5)):
            self.args.preset = preset
            self.args.run_dir = self.root / preset
            report = self.lab.train(self.args)
            status = (self.args.run_dir / 'status.json').read_text()
            self.assertEqual(report, json.loads(status))
            self.assertNotIn(str(self.root), status)
            self.assertNotIn('private-', status)
            down, up, info = _read_adapter(self.args.run_dir / 'best.npz')
            self.assertEqual((info['rank'], info['step']), (rank, 1))
            self.assertEqual(info['adapter_sha256'], report['adapter_sha256'])
            for split in ('train', 'validation'):
                self.assertEqual(info[f'{split}_sha256'], digest(self.root / f'{split}.npz'))
            _, val = self.lab.read_banks(self.root, 'cpu')
            self.assertEqual(report['validation'], self.lab.evaluate(val, (down, up)))
            self.assertEqual(report['validation']['gallery'], 24)
            self.assertEqual(report['validation_captioned']['gallery'], 17)
            self.assertEqual(report['validation_captioned']['queries'], 20)
            with self.assertRaises(FileExistsError):
                self.lab.train(self.args)

    def test_changing_validation_does_not_change_fitted_weights(self):
        import numpy as np

        original = self.lab.train(self.args)
        self.args.run_dir = self.root / 'changed'
        row = self.rows['validation']
        np.savez(self.root / 'validation.npz', **{**row, 'text': -row['text']})
        changed = self.lab.train(self.args)
        self.assertNotEqual(original['validation_sha256'], changed['validation_sha256'])
        with np.load(self.root / 'run/best.npz', allow_pickle=False) as first, \
                np.load(self.root / 'changed/best.npz', allow_pickle=False) as second:
            for field in ('down', 'up'):
                np.testing.assert_array_equal(first[field], second[field])

    def test_refuses_changed_training_bank_or_unknown_preset(self):
        banks = self.lab.read_banks(self.root, 'cpu')
        (self.root / 'train.npz').write_bytes(b'changed')
        with patch.object(self.lab, 'read_banks', return_value=banks):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.lab.train(self.args)
        self.assertFalse((self.args.run_dir / 'best.npz').exists())
        self.args.preset = 'other'
        with self.assertRaisesRegex(ValueError, 'preset'):
            self.lab.train(self.args)

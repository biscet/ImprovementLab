"""CPU checks for the two fixed caption-alignment adapters."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.coach_core.files import digest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'torch')), 'Needs NumPy and torch')
class MuQAlignmentTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from scripts import muq_alignment
        from scripts.muq_data import IDENTITY

        self.lab = muq_alignment
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(banks=self.root, run_dir=self.root / 'run', preset='broad')
        self.rows = {}
        rng = np.random.default_rng(42)
        for split in ('train', 'validation'):
            audio = rng.normal(size=(30, 512)).astype('float32')
            ids = np.asarray([f'private-{split}-{i}' for i in range(len(audio))])
            row = dict(IDENTITY, split=split, audio=audio, audio_ids=ids,
                       text=rng.normal(size=(18, 512)).astype('float32'),
                       target_ids=ids[np.arange(18) % 12])
            if split == 'train':
                row.update(auxiliary_text=rng.normal(size=(4, 512)).astype('float32'),
                           auxiliary_indices=np.array([[0, 1, 2, 2, 3, 0], [20, 21, 22, 23, 24, 21]]))
            self.rows[split] = row
            np.savez(self.root / f'{split}.npz', **row)

    def test_alignment_matches_primal_ridge_and_dense_svd(self):
        import numpy as np

        rng = np.random.default_rng(7)

        def rows(n):
            matrix = rng.normal(size=(n, 12))
            return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

        x, paired, tags, audio = rows(25), rows(25), rows(40), rows(110)
        models = self.lab.fit(x, paired, tags, audio)
        eye = np.eye(12)
        mt, mb, ma = x.mean(0), paired.mean(0), audio.mean(0)
        gate = np.linalg.solve(x.T @ x + 10 * len(x) / len(tags) * tags.T @ tags + .1 * eye, x.sum(0))
        gate /= mt @ gate
        centered = eye - np.outer(gate, mt)
        queries = x @ centered
        order = np.argsort(-(queries @ audio.T), axis=1, kind='stable')

        def margin(k, penalty):
            pairs = paired - audio[order[:, :k]].mean(axis=1)
            design = (x @ gate)[:, None] * pairs
            rhs = .4 - (queries * pairs).sum(axis=1)
            return np.linalg.solve(design.T @ design + penalty * eye, design.T @ rhs)

        short = margin(5, 10.)
        cov = len(audio) * (np.cov(audio.T, bias=True) + np.cov(paired.T, bias=True)) / 2
        diff = np.linalg.solve(cov + 5. * eye, mb - ma)
        diff *= np.linalg.norm(mb - ma) / np.linalg.norm(diff)
        blend = (short + margin(100, 2.) + 1.5 * diff) / 3
        down, up = models['broad']
        np.testing.assert_allclose(down @ up, np.outer(gate, blend - mt), atol=1e-12)

        f = x - mt
        ridge = np.linalg.solve(f.T @ f + 3. * eye, f.T @ (paired - mb))
        u, s, v = np.linalg.svd(centered @ ridge)
        truncated = (u[:, :7] * s[:7]) @ v[:7]
        down, up = models['narrow8']
        np.testing.assert_allclose(down @ up, np.outer(gate, short - mt) + .1 * truncated, atol=1e-12)

    def test_tiny_bank_and_degenerate_alignment(self):
        import numpy as np

        vec = np.eye(1, 12)
        models = self.lab.fit(vec, vec, vec, vec)
        for name, rank in (('broad', 1), ('narrow8', 8)):
            down, up = models[name]
            self.assertEqual(down.shape, (12, rank))
            self.assertEqual(up.shape, (rank, 12))
            self.assertTrue(np.isfinite(down @ up).all())
        for data in [(vec, vec, vec, vec[:0]), (vec, vec, vec, vec[:, :6]),
                     (vec, vec * np.nan, vec, vec), (vec, np.vstack((vec, vec)), vec, vec),
                     (np.vstack((vec, -vec)), np.vstack((vec, vec)), vec, vec)]:
            with self.assertRaises(ValueError):
                self.lab.fit(*data)

    def test_exports_are_replayable_and_contain_no_identifiers(self):
        from scripts.muq_merge import _read_adapter

        for name, rank in (('broad', 1), ('narrow8', 8)):
            self.args.preset = name
            self.args.run_dir = self.root / name
            report = self.lab.train(self.args)
            status = (self.args.run_dir / 'status.json').read_text()
            self.assertEqual(json.loads(status), report)
            self.assertNotIn('private-', status)
            self.assertNotIn(str(self.root), status)
            down, up, info = _read_adapter(self.args.run_dir / 'best.npz')
            self.assertEqual((info['rank'], info['step']), (rank, 1))
            self.assertEqual(info['adapter_sha256'], report['adapter_sha256'])
            for split in ('train', 'validation'):
                self.assertEqual(info[split + '_sha256'], digest(self.root / (split + '.npz')))
            _, val = self.lab.read_banks(self.root, 'cpu')
            self.assertEqual(self.lab.evaluate(val, (down, up)), report['validation'])
            self.assertEqual(report['validation']['gallery'], 30)
            self.assertEqual(report['validation_captioned']['gallery'], 12)
            self.assertEqual(report['tagged_recordings'], 5)
            with self.assertRaises(FileExistsError):
                self.lab.train(self.args)

    def test_validation_never_changes_the_fit(self):
        import numpy as np

        for preset in self.lab.PRESETS:
            self.args.preset = preset
            original = self.root / (preset + '-one')
            self.args.run_dir = original
            row = self.rows['validation']
            np.savez(self.root / 'validation.npz', **row)
            first = self.lab.train(self.args)
            self.args.run_dir = self.root / (preset + '-two')
            np.savez(self.root / 'validation.npz', **{**row, 'text': -row['text']})
            second = self.lab.train(self.args)
            self.assertNotEqual(first['validation_sha256'], second['validation_sha256'])
            with np.load(original / 'best.npz', allow_pickle=False) as a, \
                    np.load(self.args.run_dir / 'best.npz', allow_pickle=False) as b:
                for key in ('down', 'up'):
                    np.testing.assert_array_equal(a[key], b[key])

    def test_rejects_overlapping_distractors_and_unknown_preset(self):
        import numpy as np

        self.args.preset = 'other'
        with self.assertRaisesRegex(ValueError, 'preset'):
            self.lab.train(self.args)
        self.args.preset = 'broad'
        self.rows['train']['auxiliary_indices'][1, 0] = 0
        np.savez(self.root / 'train.npz', **self.rows['train'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.lab.train(self.args)
        self.assertFalse((self.args.run_dir / 'best.npz').exists())

    def test_blend_matches_weighted_residuals_and_preserves_lineage(self):
        import torch
        from scripts.muq_blend import blend
        from scripts.muq_merge import _read_adapter
        from scripts.muq_train import project

        self.lab.train(self.args)
        self.args.first = self.args.run_dir / 'best.npz'
        self.args.run_dir = self.root / 'second'
        self.args.preset = 'narrow8'
        self.lab.train(self.args)
        self.args.second = self.args.run_dir / 'best.npz'
        self.args.share = .25
        self.args.run_dir = self.root / 'blend'
        report = blend(self.args)
        self.assertEqual(report['rank'], 9)
        self.assertEqual(report['first_sha256'], digest(self.args.first))
        self.assertEqual(report['second_sha256'], digest(self.args.second))
        d, u, _ = _read_adapter(self.args.run_dir / 'best.npz')
        a, b, _ = _read_adapter(self.args.first)
        c, e, _ = _read_adapter(self.args.second)
        _, val = self.lab.read_banks(self.root, 'cpu')
        x = val.text
        target = torch.nn.functional.normalize(x + .75 * (x @ a) @ b + .25 * (x @ c) @ e)
        torch.testing.assert_close(project(x, (d, u)), target)
        with self.assertRaises(FileExistsError):
            blend(self.args)

    def test_blend_rejects_mismatches_and_invalid_shares(self):
        import numpy as np
        from scripts.muq_blend import blend

        self.lab.train(self.args)
        self.args.first = self.args.second = self.args.run_dir / 'best.npz'
        self.args.run_dir = self.root / 'blend'
        for share in [0., 1., float('nan'), -1.]:
            self.args.share = share
            with self.assertRaisesRegex(ValueError, 'share'):
                blend(self.args)
        self.args.share = .25
        row = self.rows['validation']
        np.savez(self.root / 'validation.npz', **{**row, 'text': -row['text']})
        with self.assertRaisesRegex(ValueError, 'banks'):
            blend(self.args)
        self.assertFalse((self.args.run_dir / 'best.npz').exists())

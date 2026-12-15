"""Small CPU checks for a tag-based correction to an existing MuQ adapter."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.coach_core.files import digest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'torch')), 'Needs NumPy and torch')
class MuQTagContrastTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch
        from scripts import muq_tagcontrast
        from scripts.muq_data import IDENTITY

        self.lab = muq_tagcontrast
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(banks=self.root, from_adapter=self.root / 'parent.npz',
                                    run_dir=self.root / 'fit')
        rng = np.random.default_rng(59)
        self.parent = tuple(torch.from_numpy(.02 * rng.standard_normal(shape, dtype=np.float32))
                            for shape in ((512, 3), (3, 512)))
        self.rows = {}
        for split in ('train', 'validation'):
            audio = rng.standard_normal((24, 512), dtype=np.float32)
            ids = np.asarray([f'private-{split}-{i}' for i in range(len(audio))])
            row = dict(IDENTITY, split=split, audio=audio, audio_ids=ids,
                       text=audio[[0, 1, 2, 1]].copy(), target_ids=ids[[0, 1, 2, 1]])
            if split == 'train':
                row.update(auxiliary_text=rng.standard_normal((16, 512), dtype=np.float32),
                           auxiliary_indices=np.array([list(range(16)) + [0], list(range(4, 20)) + [21]]))
            self.rows[split] = row
        self.save_inputs()

    def save_inputs(self):
        import numpy as np

        provenance = {}
        for split, row in self.rows.items():
            path = self.root / f'{split}.npz'
            np.savez(path, **row)
            provenance[split + '_sha256'] = digest(path)
        self.lab._export(self.args.from_adapter, self.parent, 8, provenance)

    def test_linear_update_matches_direct_solve_for_a_small_rank(self):
        import numpy as np

        rng = np.random.default_rng(17)

        def rows(n):
            matrix = rng.normal(size=(n, 6))
            return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

        x, t, a = rows(5), rows(3), rows(8)
        d, u = rows(2).T * .1, rows(2)
        edges = np.array([[0, 0, 1, 2], [4, 5, 6, 7]])
        down, up = self.lab.fit(x, t, a, edges, (d, u))
        z = t @ (np.eye(6) + d @ u)
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        weights = np.exp(40 * z @ a[4:].T)
        weights /= weights.sum(axis=1, keepdims=True)
        target = np.stack([a[4:6].mean(0), a[6], a[7]])
        matrix = t.T @ t + 3 * x.T @ x + 3 * np.eye(6)
        correction = np.linalg.solve(matrix, t.T @ (target - weights @ a[4:]))
        np.testing.assert_allclose(down @ up, d @ u + .25 * correction, rtol=1e-5, atol=1e-7)
        with self.assertRaisesRegex(ValueError, 'positive'):
            self.lab.fit(x, t, a, edges[:, :-1], (d, u))

    def test_export_preserves_parent_and_reports_replayed_metrics(self):
        import torch

        parent_digest = digest(self.args.from_adapter)
        report = self.lab.train(self.args)
        content = (self.args.run_dir / 'status.json').read_text()
        self.assertEqual(report, json.loads(content))
        self.assertNotIn(str(self.root), content)
        self.assertNotIn('private-', content)
        self.assertEqual(report['parent_sha256'], parent_digest)
        self.assertEqual(digest(self.args.from_adapter), parent_digest)
        down, up, info = self.lab._read_adapter(self.args.run_dir / 'best.npz')
        self.assertEqual((info['rank'], info['step']), (15, 9))
        self.assertEqual(info['adapter_sha256'], report['adapter_sha256'])
        for part in ('train', 'validation'):
            self.assertEqual(info[part + '_sha256'], digest(self.root / f'{part}.npz'))
        self.assertTrue(torch.equal(down[:, :3], self.parent[0]))
        self.assertTrue(torch.equal(up[:3], self.parent[1]))
        _, val = self.lab.read_banks(self.root, 'cpu')
        self.assertEqual(self.lab.evaluate(val, (down, up)), report['validation'])
        self.assertEqual(report['validation_captioned']['gallery'], 3)
        self.assertEqual(report['train_tags']['queries'], 16)
        with self.assertRaises(FileExistsError):
            self.lab.train(self.args)

    def test_fit_ignores_validation_vectors_and_recording_names(self):
        import numpy as np
        import torch

        self.lab.train(self.args)
        before = self.lab._read_adapter(self.args.run_dir / 'best.npz')
        self.rows['validation']['text'] *= -1
        self.rows['validation']['target_ids'] = self.rows['validation']['audio_ids'][[5, 6, 7, 8]]
        for row in self.rows.values():
            for field in ('audio_ids', 'target_ids'):
                row[field] = np.asarray(['changed-' + name for name in row[field]])
        self.save_inputs()
        self.args.run_dir = self.root / 'relabelled'
        self.lab.train(self.args)
        after = self.lab._read_adapter(self.args.run_dir / 'best.npz')
        for i in (0, 1):
            self.assertTrue(torch.equal(before[i], after[i]))
        for field in ('train_sha256', 'validation_sha256'):
            self.assertNotEqual(before[2][field], after[2][field])

    def test_refuses_stale_parent_and_crossed_labels(self):
        import numpy as np

        self.rows['validation']['text'] *= -1
        np.savez(self.root / 'validation.npz', **self.rows['validation'])
        with self.assertRaisesRegex(ValueError, 'parent'):
            self.lab.train(self.args)
        self.rows['train']['auxiliary_indices'][1, 0] = 0
        self.save_inputs()
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.lab.train(self.args)
        self.assertFalse((self.args.run_dir / 'best.npz').exists())

    def test_multiple_positive_tags_count_once(self):
        import torch

        audio = torch.eye(8)
        bank = SimpleNamespace(audio=audio, auxiliary=audio[[7, 0]],
                               edges=torch.tensor([[0, 0, 1], [1, 7, 6]]))
        metrics = self.lab._tag_metrics(bank, (torch.zeros(8, 1), torch.zeros(1, 8)))
        self.assertEqual((metrics['queries'], metrics['hits_at_1'], metrics['hits_at_5']), (2, 1, 1))
        self.assertAlmostEqual(metrics['mrr'], (1 + 1 / 7) / 2)

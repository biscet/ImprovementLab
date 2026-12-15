import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.coach_core.files import digest
from scripts.muq_merge import BIAS, IDENTITY, WEIGHT, WEIGHTS, merge


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('numpy', 'torch')),
                     'Requires NumPy and PyTorch')
class MuQMergeTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / 'mulan'
        self.base.mkdir()
        self.output = self.root / 'merged'
        self.adapter = self.root / 'head.npz'
        rng = np.random.default_rng(59)
        self.head = dict(IDENTITY, step=42, train_sha256='1' * 64, validation_sha256='2' * 64,
                         down=rng.normal(size=(512, 4)).astype('float32') * 0.03,
                         up=rng.normal(size=(4, 512)).astype('float32') * 0.03)
        np.savez(self.adapter, **self.head)
        self.state = {
            'mulan.text_to_latents.weight': torch.from_numpy(rng.standard_normal((512, 768), dtype=np.float32)),
            'mulan.text_to_latents.bias': torch.linspace(-1, 1, 512),
            'mulan.audio_to_latents.bias': torch.arange(512, dtype=torch.float32),
        }
        torch.save(self.state, self.base / 'pytorch_model.bin')
        (self.base / 'config.json').write_text('{}')
        self.hashes = {file.name: digest(file) for file in self.base.iterdir()}
        patched = patch.dict(WEIGHTS, mulan=self.hashes)
        patched.start()
        self.addCleanup(patched.stop)

    def test_round_trip_matches_post_normalization_and_preserves_audio(self):
        import torch
        from torch.nn.functional import linear, normalize

        info = merge(self.root, self.adapter, self.output)
        self.assertEqual(info, json.loads((self.output / 'merge.json').read_text()))
        self.assertNotIn(str(self.root), json.dumps(info))
        self.assertEqual(info['adapter_sha256'], digest(self.adapter))
        self.assertEqual(info['rank'], 4)
        self.assertEqual(info['step'], 42)
        for name, sha in self.hashes.items():
            self.assertEqual(sha, digest(self.base / name))
            self.assertEqual(info['files'][name], digest(self.output / name))
        result = torch.load(self.output / 'pytorch_model.bin', map_location='cpu', weights_only=True)
        self.assertEqual(result.keys(), self.state.keys())
        key = 'mulan.audio_to_latents.bias'
        self.assertTrue(torch.equal(result[key], self.state[key]))
        features = torch.randn(5, 768, generator=torch.Generator().manual_seed(74))
        features[0].zero_()  # A missed bias correction must fail even with large weights.
        original = normalize(linear(features, self.state[WEIGHT], self.state[BIAS]))
        adapted = normalize(original + original @ torch.from_numpy(self.head['down'])
                            @ torch.from_numpy(self.head['up']))
        merged = normalize(linear(features, result[WEIGHT], result[BIAS]))
        torch.testing.assert_close(merged, adapted, rtol=2e-5, atol=1e-6)

    def test_rejects_mismatched_metadata_and_bad_matrices(self):
        import numpy as np

        for field, value in (('model', 'other'), ('revision', 'bad'), ('kind', 'unknown'),
                             ('protocol', 'other'), ('step', -1), ('train_sha256', '2' * 64),
                             ('validation_sha256', 'missing'), ('down', self.head['down'].T),
                             ('up', self.head['up'].astype('float64')),
                             ('up', np.full_like(self.head['up'], np.nan))):
            with self.subTest(field=field):
                np.savez(self.adapter, **{**self.head, field: value})
                with self.assertRaises(ValueError):
                    merge(self.root, self.adapter, self.output)
                self.assertFalse(self.output.exists())

    def test_rejects_unpinned_base_and_wrong_projection(self):
        import torch

        self.state.pop(BIAS)
        weights = self.base / 'pytorch_model.bin'
        torch.save(self.state, weights)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            merge(self.root, self.adapter, self.output)
        self.hashes[weights.name] = digest(weights)
        with self.assertRaisesRegex(ValueError, 'projection'):
            merge(self.root, self.adapter, self.output)
        self.assertFalse(self.output.exists())

    def test_abort_does_not_publish_or_replace_a_directory(self):
        before = set(self.root.iterdir())
        with patch('torch.save', side_effect=OSError('out of space')):
            with self.assertRaises(OSError):
                merge(self.root, self.adapter, self.output)
        self.assertEqual(before, set(self.root.iterdir()))
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            merge(self.root, self.adapter, self.output)
        self.assertEqual(list(self.output.iterdir()), [])

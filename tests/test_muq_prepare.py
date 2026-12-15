"""Small offline fixtures for the MuQ caption adaptation protocol."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import muq_prepare as prep
from scripts.coach_core.files import digest, write_rows

HAS_AUDIO = all(importlib.util.find_spec(p) for p in ('numpy', 'scipy', 'soundfile', 'torch'))


class MuQPreparation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.output = self.root / 'out'
        self.items, self.tags, self.captions = [], [], []
        for part in prep.SPLITS:
            uid = part + '-caption'
            # The primary gallery has all free descriptions in test.
            self.tags.append(dict(item_id=uid, split='test', text='held out', kind=prep.CAPTION))
            self.captions.append(dict(item_id=uid, split=part, parent_split='test', kind=prep.CAPTION,
                                      text=part, text_group=part, artist_component=part))
            for suffix in ('-a', '-b', '-caption'):
                track = part + suffix
                path = self.root / track
                path.write_bytes(track.encode())
                source = 'test' if track == uid else part
                self.items.append(dict(id=track, split=source, path=track, sha256=digest(path)))
                if track != uid:
                    self.tags.append(dict(item_id=track, split=part, text='drums', kind='catalog_tags'))
        self.tags.append(dict(self.tags[1]))
        self.tags.append(dict(self.tags[1], text='bass'))
        self.tags.append(dict(self.tags[1], text='piano'))
        self.mocks = patch.dict(prep.MANIFESTS, {})
        self.mocks.start()
        self.addCleanup(self.mocks.stop)
        self.write_fixtures()

    def write_fixtures(self):
        for file, rows in zip(prep.MANIFESTS, (self.items, self.tags, self.captions), strict=True):
            path = self.root / 'profiles' / file
            write_rows(path, rows)
            prep.MANIFESTS[file] = digest(path)

    def test_primary_captions_excluded_across_all_splits(self):
        for split in prep.SPLITS:
            gallery, queries, tags = prep._examples(self.root, split, 0)
            self.assertEqual(len(gallery), 3)
            self.assertTrue(all(i['id'].startswith(split) for i in gallery))
            self.assertEqual(queries, [(split, split + '-caption')])
            self.assertTrue(all(t != 'held out' for t, _ in tags))
        gallery, _, tags = prep._examples(self.root, 'train', 1)
        self.assertEqual(len(gallery), 2)
        self.assertEqual(len({uid for _, uid in tags}), 1)

    def test_identity_and_disjointness_checks(self):
        for split, limit in [('debug', 0), ('validation', 5), ('train', -1)]:
            with self.assertRaises(ValueError):
                prep._examples(self.root, split, limit)
        for row, key, wrong in [(self.captions[0], 'artist_component', 'test'),
                                (self.captions[1], 'text_group', 'train'),
                                (self.captions[0], 'parent_split', 'train'),
                                (self.items[0], 'sha256', self.items[-1]['sha256']),
                                (self.tags[1], 'split', 'validation')]:
            with patch.dict(row, {key: wrong}), self.subTest(key=key):
                self.write_fixtures()
                with self.assertRaises(ValueError):
                    prep._examples(self.root, 'test', 0)
        (self.root / 'profiles/items.jsonl').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'manifest SHA-256'):
            prep._examples(self.root, 'train', 0)

    @unittest.skipUnless(HAS_AUDIO, 'needs optional MuQ numeric dependencies')
    def test_center_repeat_resampling_and_audio_hash(self):
        import numpy as np
        import soundfile as sf

        row = self.items[0]
        path = self.root / row['path']
        for rate, n in [(24000, 240004), (24000, 3), (12000, 300)]:
            wave = np.arange(n, dtype=np.float32) / n
            sf.write(path, np.stack((wave, wave), axis=1), rate, format='WAV', subtype='FLOAT')
            row['sha256'] = digest(path)
            clip = prep._waveform(self.root, row)
            self.assertEqual(clip.shape, (240000,))
            self.assertEqual(clip.dtype, np.float32)
            if n == 240004:
                np.testing.assert_array_equal(clip, wave[2:-2])
            else:
                period = n * 24000 // rate
                np.testing.assert_array_equal(clip[:period], clip[period:period * 2])
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'audio SHA-256'):
            prep._waveform(self.root, row)

    @unittest.skipUnless(HAS_AUDIO, 'needs optional MuQ numeric dependencies')
    def test_fake_encoder_roundtrip_without_weights(self):
        import numpy as np
        import torch

        def encode(*, texts):
            self.assertEqual(len({len(x) for x in texts}), 1)
            return torch.nn.functional.one_hot(torch.tensor([ord(x[0]) for x in texts]), 512) * 2

        model = Mock(side_effect=encode)
        model.mulan_module.text.tokenizer.side_effect = lambda texts, **kwargs: {'input_ids': texts}
        model.mulan_module.get_audio_latents.side_effect = lambda wave: torch.ones(len(wave), 512)
        with patch.object(prep, '_local_model', return_value=model), \
                patch.object(prep, '_waveform', return_value=np.zeros(240000, dtype=np.float32)):
            for split in prep.SPLITS:
                prep.prepare(self.root, self.root, self.output, split, 'cpu', 2)
                with np.load(self.output / (split + '.npz'), allow_pickle=False) as data:
                    self.assertEqual(data['split'].item(), split)
                    self.assertEqual(data['protocol'].item(), 'sbs-caption-v1')
                    self.assertEqual(data['audio'].shape, (3, 512))
                    self.assertEqual(data['text'].shape, (1, 512))
                    self.assertEqual(data['target_ids'].tolist(), [split + '-caption'])
                    np.testing.assert_allclose(np.linalg.norm(data['audio'], axis=1), 1, atol=1e-6)
                    self.assertEqual(data['text'][0, ord(split[0])], 1)
                    if split == 'train':
                        self.assertEqual(data['auxiliary_indices'].dtype, np.int64)
                        self.assertEqual(data['auxiliary_indices'].shape, (2, 4))
                        self.assertEqual(data['auxiliary_text'].argmax(axis=1).tolist(), list(map(ord, 'bdp')))
                    else:
                        self.assertNotIn('auxiliary_indices', data)
                        self.assertNotIn('auxiliary_text', data)
        with self.assertRaises(ValueError):
            prep._normalized(torch.zeros(1, 512), 1)

    def test_offline_loader_only_reads_pinned_files(self):
        torch = Mock()
        factory = Mock()
        with tempfile.TemporaryDirectory() as work, patch.dict(sys.modules, {'muq': factory, 'torch': torch}):
            checks = {}
            for part, files in prep.WEIGHTS.items():
                source = self.root / part
                source.mkdir()
                checks[part] = {}
                for name in files:
                    f = source / name
                    f.write_text('{"text_model": {}, "audio_model": {}}')
                    checks[part][name] = digest(f)
            with patch.object(prep, 'WEIGHTS', checks):
                prep._local_model(self.root, Path(work), 'cpu')
                config = factory.MuQMuLan.call_args.kwargs['config']
                self.assertIn('xlm-roberta', config['text_model']['name'])
                self.assertIn('MuQ', config['audio_model']['name'])
                self.assertEqual(torch.load.call_args.kwargs,
                                 dict(map_location='cpu', mmap=True, weights_only=True))
                factory.MuQMuLan.return_value.load_state_dict.assert_called_once_with(
                    torch.load.return_value, strict=True, assign=True)
                (self.root / 'mulan/pytorch_model.bin').write_bytes(b'changed')
                with tempfile.TemporaryDirectory() as other, self.assertRaisesRegex(ValueError, 'model SHA-256'):
                    prep._local_model(self.root, Path(other), 'cpu')

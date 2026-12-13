import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import clap_data
from scripts.clap_test_data import held_out, prepare_test
from scripts.coach_core.files import atomic_json, digest, write_rows


class HeldOutTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.root, self.run = home / 'data', home / 'run'
        self.out = self.run / 'heldout'
        (self.root / 'profiles').mkdir(parents=True)
        self.library, self.pairs, self.triplets = [], [], []
        for split in ('train', 'validation', 'test'):
            for tag in 'abc':
                uid = split + tag
                source = self.root / uid
                source.write_text(uid)
                self.library.append(dict(id=uid, path=uid, sha256=digest(source), split=split))
                self.pairs.append(dict(item_id=uid, text=' ' + tag + ' ', split=split))
            self.triplets.append(dict(anchor=split + 'a', positive=split + 'b', negative=split + 'c',
                                      axis='genre', split=split))
        self.write()
        model = home / 'model'
        model.mkdir()
        for filename in clap_data.BASE:
            (model / filename).write_text(filename)
        atomic_json(self.root / clap_data.FILES[3], dict(id='model', revision='rev'))
        self.cfg = dict(model='model', revision='rev', model_dir=str(model), dataset=str(self.root),
                        weights_sha256=digest(model / 'pytorch_model.bin'), run_dir=str(self.run))

    def write(self):
        for name, rows in zip(clap_data.FILES, [self.library, self.pairs, self.triplets]):
            write_rows(self.root / name, rows)

    def test_only_test_audio_and_labels(self):
        library, rows = held_out(self.root)
        self.assertEqual(list(library), ['testa', 'testb', 'testc'])
        self.assertEqual(rows['pairs'], [['testa', 'a'], ['testb', 'b'], ['testc', 'c']])
        self.assertEqual(rows['triplets'], [['testa', 'testb', 'testc', 'genre']])

    def test_rejects_leakage_in_either_direction(self):
        for row, key, value in [(self.pairs[0], 'item_id', 'testa'),
                                (self.triplets[-1], 'anchor', 'validationa'),
                                (self.triplets[-1], 'positive', 'testc'),
                                (self.library[-1], 'sha256', self.library[0]['sha256']),
                                (self.library[-1], 'id', 'traina'),
                                (self.pairs[-1], 'text', '  ')]:
            with self.subTest(key=key, value=value), patch.dict(row, {key: value}):
                self.write()
                with self.assertRaises(ValueError):
                    prepare_test(self.cfg, self.out, 1)
                self.assertFalse(self.out.exists())

    def test_training_cache_and_identity_protected(self):
        cache = self.run / 'features-training'
        cache.mkdir(parents=True)
        meta = dict(cache=cache.name, identity=clap_data.identity(self.cfg))
        atomic_json(self.run / 'prepared.json', meta)
        with self.assertRaisesRegex(ValueError, 'outside the training cache'):
            prepare_test(self.cfg, cache / 'nested', 1)
        self.assertEqual(list(cache.iterdir()), [])
        self.pairs[-1]['text'] = 'edited'
        self.write()
        with self.assertRaisesRegex(ValueError, 'changed since training'):
            prepare_test(self.cfg, self.out, 1)

    def test_no_reuse_of_unverified_cache(self):
        cache = self.out / 'test-features'
        cache.mkdir(parents=True)
        (cache / (self.library[-1]['sha256'] + '.npy')).write_bytes(b'unverified')
        with self.assertRaisesRegex(ValueError, 'Unverified'):
            prepare_test(self.cfg, self.out, 1)

    def prepare_fixture(self):
        import numpy as np

        # Exercise the real cache_one and its source checks without a model download.
        wave = np.arange(600000, dtype=np.float32)[:, None]
        reader = Mock(return_value=(wave, 48000))
        extractor = Mock(return_value={'input_features': np.zeros((1, 1, 1001, 64))})
        modules = {'soundfile': Mock(read=reader), 'scipy.signal': Mock()}
        with patch.dict(sys.modules, modules), patch.object(clap_data, 'extractor', extractor,
                                                           create=True), \
                patch('scripts.clap_test_data.ProcessPoolExecutor') as pool:
            pool.return_value.__enter__.return_value.map.side_effect = (
                lambda fn, jobs, **opts: map(fn, jobs))
            paths, _ = prepare_test(self.cfg, self.out, 1)
        self.assertEqual(extractor.call_count, 3)
        for call in extractor.call_args_list:
            np.testing.assert_array_equal(call.args[0], wave[60000:540000, 0])
        return paths

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'Requires numpy')
    def test_center_only_and_reuse_rechecks_source_and_features(self):
        paths = self.prepare_fixture()
        with patch('scripts.clap_test_data.ProcessPoolExecutor') as pool:
            self.assertEqual(prepare_test(self.cfg, self.out, 1)[0], paths)
            pool.assert_not_called()
        source = self.root / 'testa'
        source.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Invalid source'):
            prepare_test(self.cfg, self.out, 1)
        source.write_text('testa')
        paths['testb'].write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Test features changed'):
            prepare_test(self.cfg, self.out, 1)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'Requires numpy')
    def test_invalid_source_leaves_no_partial_cache(self):
        (self.root / 'testb').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Invalid source'):
            self.prepare_fixture()
        self.assertEqual(list(self.out.iterdir()), [])

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'Requires numpy')
    def test_multiple_views_rejected_even_with_matching_hash(self):
        import numpy as np

        path = self.prepare_fixture()['testa']
        np.save(path, np.zeros((3, 1, 1001, 64), dtype=np.float16))
        manifest = path.parent / 'manifest.json'
        meta = json.loads(manifest.read_text())
        meta['files'][path.name] = digest(path)
        atomic_json(manifest, meta)
        with self.assertRaisesRegex(ValueError, 'Invalid center-crop'):
            prepare_test(self.cfg, self.out, 1)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'Requires numpy')
    def test_duplicate_content_is_prepared_once_and_every_source_checked(self):
        original = self.library[-1]
        self.library.append(dict(original, id='copy', path='copy'))
        self.pairs.append(dict(item_id='copy', text='second caption', split='test'))
        (self.root / 'copy').write_text(original['id'])
        self.write()
        paths = self.prepare_fixture()
        self.assertEqual(paths['copy'], paths[original['id']])
        (self.root / original['path']).write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Invalid source'):
            prepare_test(self.cfg, self.out, 1)

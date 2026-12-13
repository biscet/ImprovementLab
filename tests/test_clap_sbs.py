import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.clap_data import examples, wait_for_gpu


class ClapManifestTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'profiles').mkdir()
        self.library, pairs, self.triples = [], [], []
        for split in ('train', 'validation', 'test'):
            for tag in 'abc':
                self.library.append(dict(id=split + tag, split=split, sha256=split + tag))
                pairs.append(dict(item_id=split + tag, split=split, text='drum' if tag != 'b' else 'piano'))
            self.triples.append(dict(anchor=split + 'a', positive=split + 'b', negative=split + 'c',
                                     split=split, axis='genre'))
        self.write('library', self.library)
        self.write('profiles/text_pairs', pairs)
        self.write('profiles/audio_triplets', self.triples)

    def write(self, name, rows):
        (self.root / (name + '.jsonl')).write_text(''.join(json.dumps(r) + '\n' for r in rows))

    def test_test_audio_never_in_cache(self):
        items, examples_by_split = examples(self.root)
        self.assertEqual(len(items), 6)
        self.assertEqual(set(examples_by_split), {'train', 'validation'})
        self.assertEqual(len(examples_by_split['train']['pairs']), 3)

    def test_split_leakage_rejected(self):
        self.triples[0]['positive'] = 'validationa'
        self.write('profiles/audio_triplets', self.triples)
        with self.assertRaisesRegex(ValueError, 'cross-split'):
            examples(self.root)

    def test_duplicate_audio_rejected(self):
        self.library[-1]['sha256'] = self.library[0]['sha256']
        self.write('library', self.library)
        with self.assertRaisesRegex(ValueError, 'Identical audio'):
            examples(self.root)

    def test_wait_requires_exact_gpu_and_two_ready_probes(self):
        uuid = 'GPU-' + '-'.join('1' * n for n in (8, 4, 4, 4, 12))
        def probe(name, free):
            return subprocess.CompletedProcess([], 0, stdout=f'{name}, {free}\n')
        calls = [subprocess.CalledProcessError(1, 'nvidia-smi'), probe(uuid, 100),
                 probe(uuid, 999), probe('other', 999), probe(uuid, 999), probe(uuid, 999)]
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=uuid), \
                patch('scripts.clap_data.subprocess.run', side_effect=calls) as run, \
                patch('scripts.clap_data.time.sleep'):
            wait_for_gpu(self.root, 500)
            self.assertEqual(run.call_count, 6)
            self.assertFalse((self.root / 'waiting.json').exists())
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0,1'), self.assertRaises(ValueError):
            wait_for_gpu(self.root, 500)

    def test_status_works_without_training_dependencies(self):
        repo = Path(__file__).resolve().parents[1]
        cfg = json.loads((repo / 'configs/clap-sbs.example.json').read_text())
        cfg['run_dir'] = str(self.root / 'private')
        recipe = self.root / 'recipe.json'
        recipe.write_text(json.dumps(cfg))
        check = subprocess.run([sys.executable, '-B', 'coach.py', 'music', 'clap', 'status',
                                '--config', str(recipe)], cwd=repo, check=True, capture_output=True)
        self.assertEqual(json.loads(check.stdout)['status'], 'not_started')
        self.assertFalse((self.root / 'private').exists())


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),
                     'Requires torch and numpy')
class ClapLearningTest(unittest.TestCase):
    def test_positive_mask_and_gradients(self):
        import torch
        from scripts.clap_learning import contrastive_loss, pair_index, positive_mask
        truth = pair_index([('a', 'drum'), ('a', 'dance'), ('b', 'drum'), ('c', 'dance')])
        mask = positive_mask(['a', 'b', 'c'], ['drum', 'drum', 'dance'], truth, 'cpu')
        self.assertEqual(mask.tolist(), [[1, 1, 1], [1, 1, 0], [0, 0, 1]])
        x = torch.zeros(3, 3, requires_grad=True)
        contrastive_loss(x, mask).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertLess(x.grad[1, 0], 0)
        self.assertGreater(x.grad[1, 2], 0)

    def test_lora_changes_only_low_rank_factors_and_merges(self):
        import torch
        from scripts.clap_learning import LowRank
        x = torch.randn(4, 5)
        projection = torch.nn.Linear(5, 6)
        lora = LowRank(projection, 2).eval()
        original = projection(x)
        torch.testing.assert_close(original, lora(x))
        opt = torch.optim.AdamW(lora.parameters(), lr=0.01)
        lora(x).square().mean().backward()
        opt.step()
        adapted = lora(x)
        self.assertFalse(torch.equal(adapted, original))
        torch.testing.assert_close(original, projection(x))
        torch.testing.assert_close(adapted, lora.merged()(x))

    def test_genuine_validation_ranking_with_shared_labels(self):
        import torch
        from scripts.clap_learning import evaluate
        class Model:
            def eval(self):
                pass

            def get_audio_features(self, input_features):
                return input_features

        bank = {'fast': torch.tensor([1., 0.]), 'slow': torch.tensor([0., 1.])}
        data = {'pairs': [('a', 'fast'), ('b', 'fast'), ('c', 'slow')],
                'triplets': [('a', 'b', 'c', 'genre'), ('b', 'c', 'a', 'tempo')]}
        vectors = torch.stack([bank[t] for _, t in data['pairs']])
        with patch('scripts.clap_learning.features', return_value=vectors):
            result = evaluate(Model(), bank, {}, data, 3, 'cpu')
        self.assertEqual(result['queries'], 2)
        self.assertEqual(result['gallery'], 3)
        self.assertEqual(result['triplet_macro'], 0.5)
        self.assertEqual(result['score'], 0.75)

    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'Install requirements-clap.txt')
    def test_budget_resume_and_candidate_on_cpu_fixture(self):
        import contextlib
        import io
        import signal
        import torch
        from scripts import clap_training as trainer

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(1))
                self.text_model = torch.nn.Identity()
                self.text_projection = torch.nn.Identity()

        handlers = {}

        class TinyLoss:
            def __init__(self, model, *_):
                self.model = model

            def __call__(self, step):
                if step == 0:
                    handlers[signal.SIGTERM]()
                return self.model.w.square().sum()

        def mock_export(run, model, modules, tokenizer, cfg, state):
            target = run / 'candidate'
            target.mkdir()
            (target / 'model.safetensors').write_bytes(b'fixture')

        cfg = json.loads((Path(__file__).resolve().parents[1] /
                          'configs/clap-sbs.example.json').read_text())
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            cfg.update(device='cpu', run_dir=temp, max_steps=3, warmup_steps=0)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(trainer, 'validate'))
            stack.enter_context(patch.object(trainer, 'load_prepared',
                                             return_value=({}, {'train': {}, 'validation': {}}, 'hash')))
            stack.enter_context(patch.object(trainer.ClapModel, 'from_pretrained',
                                             side_effect=lambda *a, **k: (Tiny(), {})))
            stack.enter_context(patch.object(trainer.RobertaTokenizerFast, 'from_pretrained'))
            stack.enter_context(patch.object(trainer, 'attach', return_value={}))
            stack.enter_context(patch.object(trainer, 'text_bank', return_value={}))
            stack.enter_context(patch.object(trainer, 'Objective', TinyLoss))
            stack.enter_context(patch.object(trainer, 'evaluate', return_value={'score': 0.6}))
            stack.enter_context(patch.object(trainer, 'export', side_effect=mock_export))
            stack.enter_context(patch.object(signal, 'signal', side_effect=handlers.__setitem__))
            stack.enter_context(patch.object(torch.cuda, 'get_device_name', return_value='fixture'))
            stack.enter_context(patch.object(torch.cuda, 'get_rng_state', return_value=torch.get_rng_state()))
            stack.enter_context(patch.object(torch.cuda, 'set_rng_state'))
            stack.enter_context(patch.object(torch.cuda, 'max_memory_allocated', return_value=0))
            paused = trainer.train(cfg, False)
            self.assertEqual((paused['status'], paused['step']), ('paused', 1))
            self.assertFalse((Path(temp) / 'candidate').exists())
            with self.assertRaisesRegex(ValueError, 'recipe or data changed'):
                trainer.train(dict(cfg, max_seconds=1), True)
            checkpoint = Path(temp) / 'checkpoint.pt'
            first_save = torch.load(checkpoint, weights_only=True)
            resumed = trainer.train(cfg, True)
            self.assertEqual((resumed['status'], resumed['step']), ('completed', 3))
            self.assertGreater(resumed['elapsed'], paused['elapsed'])
            (Path(temp) / 'candidate/model.safetensors').unlink()
            (Path(temp) / 'candidate').rmdir()
            # Simulate the periodic save at the final step followed by a crash
            # before the first validation. Resume must assess without another step.
            pending = torch.load(checkpoint, weights_only=True)
            pending['state'] = dict(first_save['state'], step=cfg['max_steps'])
            pending['best'] = None
            trainer.save(checkpoint, pending)
            with patch.object(trainer, 'Objective') as loss:
                completed = trainer.train(cfg, True)
                loss.return_value.assert_not_called()
            self.assertEqual((completed['status'], completed['step']), ('completed', 3))
            self.assertEqual(completed['best_step'], 3)
            self.assertGreater(completed['elapsed'], paused['elapsed'])
            self.assertEqual(completed['validation_step'], completed['step'])
            self.assertTrue((Path(temp) / 'candidate/model.safetensors').is_file())

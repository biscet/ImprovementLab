import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(pkg) for pkg in ('torch', 'numpy', 'transformers')),
                     'Install requirements-clap.txt')
class ClapFocusTest(unittest.TestCase):
    def test_parent_uses_pinned_best_weights_and_metrics(self):
        import torch
        from scripts.clap_focus import load_parent

        best = {'projection.up.weight': torch.tensor([[2.]])}
        latest = {'projection.up.weight': torch.tensor([[9.]])}
        metrics = {'score': 0.8, 'axes': {'drum': 0.75}}
        state = {'best_step': 12, 'step': 15, 'best': metrics, 'data': 'data-a', 'model': 'clap-a'}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.pt'
            torch.save({'best': best, 'weights': latest, 'state': state}, path)
            expected = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            step=12, data='data-a', model_id='clap-a')
            weights, result = load_parent(path, **expected)
            torch.testing.assert_close(weights, best)
            self.assertEqual(result, metrics)
            for key, value in [('sha256', '0' * 64), ('step', 15), ('data', 'data-b'),
                               ('model_id', 'clap-b')]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    load_parent(path, **{**expected, key: value})

    def test_drum_accuracy_requires_strictly_positive_margin(self):
        import torch
        from scripts.clap_focus import evaluate_axis

        class Model(torch.nn.Module):
            def get_audio_features(self, input_features):
                return torch.nn.functional.normalize(input_features)

        vectors = {'a': [1., 0.], 'p': [2., 0.], 'n': [0., 1.], 'tie': [0., -1.]}

        def features(paths, ids, device):
            return torch.tensor([vectors[i] for i in ids], device=device)

        correct = ['a', 'p', 'n', 'drum']
        reversed_pair = ['a', 'n', 'p', 'drum']
        tied = ['a', 'n', 'tie', 'drum']
        with patch('scripts.clap_focus.features', features):
            self.assertEqual(evaluate_axis(Model(), {}, [correct], 3, 'cpu'), 1.)
            self.assertEqual(evaluate_axis(Model(), {}, [reversed_pair], 3, 'cpu'), 0.)
            result = evaluate_axis(Model(), {}, [correct, reversed_pair, tied], 3, 'cpu')
            self.assertAlmostEqual(result, 1 / 3)

    def test_sampling_with_and_without_groups_can_repeat_rows(self):
        from scripts.clap_focus import sample_rows

        rows = [['a', 'b', 'c', 'drum'], ['d', 'e', 'f', 'tempo']]
        for groups in ([], [[rows[0]], [rows[1]]]):
            for count in (1, 5):
                with self.subTest(groups=groups, count=count):
                    batch = sample_rows(rows, groups, count)
                    self.assertEqual(len(batch), count)
                    for row in batch:
                        self.assertIn(row, rows)

    def test_interrupted_focus_selects_each_axis_independently(self):
        import contextlib
        import io
        import json
        import signal
        import torch
        from scripts import clap_focus as focus

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor([0.1, 0.2]))

            def get_audio_features(self, input_features):
                return torch.nn.functional.normalize(input_features + self.w)

        def branch(cfg, weights):
            model = Tiny()
            return model, {}, {'w': model.w}

        axes = {'kit': 1, 'strings': 1}
        parent = {'w': torch.tensor([0.1, 0.2])}
        base = {'kit': 0.3, 'strings': 0.7}
        data = {a: [['a', 'b', 'c', a]] for a in axes}
        signals = {}
        def batch(*args, **kwargs):
            if not paused:
                signals[signal.SIGTERM]()
                paused.append(True)
            return torch.tensor([[1., 0.], [1., 1.], [0., 1.]])

        paused = []
        recipe = json.loads((Path(__file__).resolve().parents[1] /
                             'configs/clap-sbs.example.json').read_text())
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            recipe.update(device='cpu', run_dir=tmp, focus_axes=axes, focus_step=13,
                          focus_checkpoint='parent.pt', focus_sha256='fixture', max_steps=2,
                          batch_size=3, warmup_steps=0)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(focus, 'validate'))
            stack.enter_context(patch.object(focus, 'load_prepared', return_value=({}, {}, 'data')))
            stack.enter_context(patch.object(focus, 'load_parent', return_value=(parent, {'axes': base})))
            stack.enter_context(patch.object(focus, 'axis_data', return_value=(data, data, {a: [] for a in axes})))
            stack.enter_context(patch.object(focus, 'audio_branch', side_effect=branch))
            stack.enter_context(patch.object(focus, 'features', side_effect=batch))
            stack.enter_context(patch.object(focus, 'evaluate_axis', side_effect=[0.3, 0.7, 0.6, 0.5]))
            export = stack.enter_context(patch.object(focus, 'export_profiles'))
            stack.enter_context(patch.object(signal, 'signal', side_effect=signals.__setitem__))
            stack.enter_context(patch.object(torch.cuda, 'get_device_name', return_value='fixture'))
            stack.enter_context(patch.object(torch.cuda, 'get_rng_state', return_value=torch.get_rng_state()))
            stack.enter_context(patch.object(torch.cuda, 'set_rng_state'))
            stack.enter_context(patch.object(torch.cuda, 'max_memory_allocated', return_value=0))
            interrupted = focus.train_focus(recipe, False)
            self.assertEqual(interrupted['status'], 'paused')
            self.assertEqual(interrupted['updates'], {'kit': 1, 'strings': 0})
            export.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'recipe or data changed'):
                focus.train_focus(dict(recipe, focus_step=14), True)
            result = focus.train_focus(recipe, True)
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['updates'], {'kit': 1, 'strings': 1})
            self.assertEqual(result['best'], {'kit': 0.6, 'strings': 0.7})
            self.assertEqual(result['best_steps'], {'kit': 2, 'strings': 0})
            selected = export.call_args.args[-1]
            self.assertFalse(torch.equal(selected['kit']['w'], parent['w']))
            torch.testing.assert_close(selected['strings']['w'], parent['w'])

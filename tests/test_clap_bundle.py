import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in
                         ('torch', 'numpy', 'transformers', 'safetensors')), 'Requires CLAP environment')
class MergedClapTest(unittest.TestCase):
    def test_select_round_trip_and_reject_partial_change(self):
        import torch
        from safetensors.torch import save_file
        from scripts.clap_profiles import select_profile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = torch.nn.Linear(2, 1)
            original = {k: v.clone() for k, v in model.state_dict().items()}
            save_file(original, str(root / 'model.safetensors'))
            spec = {'steps': {'general': 28, 'kit': 8}, 'parameters': ['weight', 'bias']}
            (root / 'profiles.json').write_text(json.dumps(spec))
            learned = {'kit.' + k: v + 1 for k, v in original.items()}
            save_file(learned, str(root / 'profiles.safetensors'))
            for _ in range(2):
                select_profile(model, root, 'kit')
                torch.testing.assert_close(model.weight, original['weight'] + 1)
            select_profile(model, root)
            torch.testing.assert_close(model.state_dict(), original)
            with self.assertRaises(ValueError):
                select_profile(model, root, 'missing')
            learned['kit.bias'] = torch.full((1,), float('nan'))
            save_file(learned, str(root / 'profiles.safetensors'))
            with self.assertRaises(ValueError):
                select_profile(model, root, 'kit')
            torch.testing.assert_close(model.state_dict(), original)

    def test_selects_validation_best_not_last_or_test(self):
        import torch
        from scripts.clap_bundle import selection
        from scripts.clap_data import fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'run_dir': tmp, 'focus_axes': {'kit': 1}, 'model': 'clap', 'revision': 'rev',
                   'focus_checkpoint': 'source.pt', 'focus_sha256': 'src', 'focus_step': 10,
                   'weights_sha256': 'base'}
            state = {'status': 'paused', 'parent_sha256': 'src', 'parent_step': 10, 'step': 5,
                     'best_steps': {'kit': 3}, 'best': {'kit': 0.9}}
            saved = {'signature': fingerprint({'recipe': cfg, 'data': 'data'}), 'state': state,
                     'best': {'kit': 'selected'}, 'weights': {'kit': 'last'}}
            records = [{'step': 3, 'validation': {'kit': 0.9}}, {'step': 5, 'validation': {'kit': 0.7}}]
            (root / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
            with patch('scripts.clap_bundle.load_parent', return_value=('parent', {'axes': {'kit': 0.2}})):
                torch.save(saved, root / 'checkpoint.pt')
                spec, weights = selection(cfg, 'data')
                self.assertEqual(weights, {'general': 'parent', 'kit': 'selected'})
                self.assertEqual(spec['steps'], {'general': 10, 'kit': 3})
                state['best_steps']['kit'] = 5
                torch.save(saved, root / 'checkpoint.pt')
                with self.assertRaisesRegex(ValueError, 'history'):
                    selection(cfg, 'data')

    def test_query_groups_avoid_counting_shared_text_twice(self):
        from scripts.clap_evaluation import query_groups
        rows = [dict(split='train', text='piano'), dict(split='validation', text='drum'),
                dict(split='test', text='piano'), dict(split='test', text='piano'),
                dict(split='test', text='drum'), dict(split='test', text='soft lead',
                                                      kind='validated_human_caption')]
        with patch('scripts.clap_evaluation.read_rows', return_value=rows):
            groups = query_groups({'dataset': 'example'})
        self.assertEqual(groups, {'free_form': {'soft lead'}, 'new_text': {'soft lead'},
                                  'repeated_text': {'drum', 'piano'}})

"""Freeze validation winners and merge CLAP audio updates into a portable local bundle."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from transformers import ClapFeatureExtractor, RobertaTokenizerFast

from scripts.clap_data import fingerprint, load_prepared
from scripts.clap_focus import load_parent
from scripts.clap_learning import attach, merge
from scripts.clap_profiles import load_clap, select_profile
from scripts.clap_training import load_base, restore
from scripts.coach_core.files import atomic_json, digest, read_rows


def selection(cfg, data):
    run = Path(cfg['run_dir'])
    path = run / 'checkpoint.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    state = saved['state']
    if saved['signature'] != fingerprint({'recipe': cfg, 'data': data}):
        raise ValueError('Recipe or data fingerprint mismatch')
    if state['status'] not in ('paused', 'exporting', 'completed'):
        raise ValueError('Stop training cleanly before merging')
    if state['parent_sha256'] != cfg['focus_sha256'] or state['parent_step'] != cfg['focus_step']:
        raise ValueError('Parent identity mismatch')
    parent, metrics = load_parent(Path(cfg['focus_checkpoint']), cfg['focus_sha256'],
                                  cfg['focus_step'], data, cfg['model'])
    if set(saved['best']) != set(cfg['focus_axes']):
        raise ValueError('Unexpected profiles')
    history = [row for row in read_rows(run / 'metrics.jsonl') if row['step'] <= state['step']]
    for axis in cfg['focus_axes']:
        if not axis.isidentifier() or axis == 'general':
            raise ValueError('Invalid profile')
        scores = {0: metrics['axes'][axis]}
        scores.update({m['step']: m['validation'][axis] for m in history})
        step = state['best_steps'][axis]
        if scores.get(step) != state['best'][axis] or max(scores.values()) != state['best'][axis]:
            raise ValueError('Selected weights disagree with validation history for ' + axis)
    spec = {'format': 'clap-merged-profiles-v1', 'base': cfg['model'], 'revision': cfg['revision'],
            'base_sha256': cfg['weights_sha256'], 'parent_sha256': state['parent_sha256'],
            'focus_sha256': digest(path), 'data': data, 'steps': {'general': state['parent_step'],
                                                                 **state['best_steps']},
            'validation': {'general': metrics, 'profiles': state['best']}}
    return spec, {'general': parent, **saved['best']}


def verify_files(root):
    hashes = json.loads((root / 'sha256.json').read_text())
    for name in ('model.safetensors', 'profiles.safetensors', 'profiles.json', 'clap_profiles.py'):
        if name not in hashes:
            raise ValueError('Missing bundle checksum')
    for name, value in hashes.items():
        if Path(name).name != name or digest(root / name) != value:
            raise ValueError('Invalid bundle file: ' + name)
    return hashes


@torch.no_grad()
def build(cfg):
    run = Path(cfg['run_dir'])
    destination = run / 'merged'
    if destination.exists():
        raise FileExistsError('Keep the existing merged directory or move it before rebuilding')
    _, _, data = load_prepared(cfg)
    spec, weights = selection(cfg, data)
    generator = torch.Generator().manual_seed(7)
    probe = torch.randn(2, 1, 1001, 64, generator=generator) * 10 - 40
    expected, replacements = {}, {}
    with TemporaryDirectory(dir=run) as tmp:
        root = Path(tmp)
        for profile, state in weights.items():
            model = load_base(cfg)
            branches = attach(model, cfg['lora_rank'])
            restore(state, {k: v for k, v in model.named_parameters() if v.requires_grad})
            model.eval()
            expected[profile] = model.get_audio_features(input_features=probe)
            merge(model, branches)
            keys = sorted(name + '.weight' for name in branches)
            if profile == 'general':
                spec['parameters'] = keys
                model.save_pretrained(root, safe_serialization=True)
                for cls in (RobertaTokenizerFast, ClapFeatureExtractor):
                    cls.from_pretrained(cfg['model_dir'], local_files_only=True).save_pretrained(root)
            else:
                if spec['parameters'] != keys:
                    raise ValueError('Profile topology changed')
                for key in keys:
                    replacements[profile + '.' + key] = model.get_parameter(key).detach().contiguous()
            del model, branches
        save_file(replacements, str(root / 'profiles.safetensors'), metadata={'format': 'pt'})
        atomic_json(root / 'profiles.json', spec)
        shutil.copyfile(Path(__file__).with_name('clap_profiles.py'), root / 'clap_profiles.py')
        upstream = Path(cfg['model_dir']) / 'README.md'
        if upstream.exists():
            shutil.copyfile(upstream, root / 'UPSTREAM_README.md')
        shutil.copyfile(Path(__file__).resolve().parents[1] / 'LICENSE', root / 'LICENSE.base')
        loaded, _ = load_clap(root)
        errors = {}
        for profile in [*weights, 'general']:
            select_profile(loaded, root, profile)
            actual = loaded.get_audio_features(input_features=probe)
            torch.testing.assert_close(actual, expected[profile], rtol=2e-4, atol=1e-5)
            errors[profile] = float((actual - expected[profile]).abs().max())
        atomic_json(root / 'merge_check.json', {'max_absolute_error': errors})
        atomic_json(root / 'sha256.json', {p.name: digest(p) for p in root.iterdir() if p.is_file()})
        verify_files(root)
        root.rename(destination)
    return {'steps': spec['steps'], 'max_absolute_error': errors, 'merged': str(destination)}

"""Measure held-out audio retrieval without choosing weights on test scores."""

import json
from collections import Counter
from pathlib import Path

import torch
from transformers import RobertaTokenizerFast

from scripts.clap_bundle import verify_files
from scripts.clap_data import FILES, fingerprint
from scripts.clap_focus import evaluate_axis
from scripts.clap_learning import evaluate, text_bank
from scripts.clap_profiles import load_clap, select_profile
from scripts.clap_test_data import prepare_test
from scripts.clap_training import load_base, validate
from scripts.coach_core.files import atomic_json, digest, read_rows


def query_groups(cfg):
    raw = list(read_rows(Path(cfg['dataset']) / FILES[1]))
    earlier = {r['text'].strip() for r in raw if r['split'] != 'test'}
    test = {r['text'].strip() for r in raw if r['split'] == 'test'}
    descriptions = {r['text'].strip() for r in raw if r['split'] == 'test'
                    and r.get('kind') == 'validated_human_caption'}
    return {'free_form': descriptions, 'new_text': test - earlier, 'repeated_text': test & earlier}


@torch.no_grad()
def test_bundle(cfg, workers):
    validate(cfg)
    size, device = cfg['batch_size'], cfg['device']
    run = Path(cfg['run_dir'])
    root = run / 'merged'
    spec = json.loads((root / 'profiles.json').read_text())
    hashes = verify_files(root)
    prepared = json.loads((run / 'prepared.json').read_text())
    if (spec['data'] != fingerprint(prepared) or spec['base'] != cfg['model']
            or spec['revision'] != cfg['revision'] or spec['base_sha256'] != cfg['weights_sha256']):
        raise ValueError('The selected bundle has a different base or dataset')
    paths, test = prepare_test(cfg, run / 'heldout', workers)
    torch.backends.cuda.matmul.allow_tf32 = True
    groups = query_groups(cfg)
    report = {'split': 'test', 'selection_split': 'validation', 'test_used_for_selection': False,
              'bundle': digest(root / 'sha256.json'), 'weights': {k: v for k, v in hashes.items()
                                                                  if k.endswith('.safetensors')},
              'steps': spec['steps'], 'clips': len(paths), 'pairs': len(test['pairs']),
              'triplets': len(test['triplets']), 'axis_counts': dict(Counter(r[3] for r in test['triplets'])),
              'window': 'Single centered crop up to 10 seconds, 48 kHz mono with CLAP repeat padding',
              'metric': 'Hit@5 per distinct query and strict positive cosine margin per triplet',
              'specialists': {}}
    for name in ('base', 'general'):
        if name == 'base':
            model = load_base(cfg).to(device)
            tokenizer = RobertaTokenizerFast.from_pretrained(cfg['model_dir'], local_files_only=True)
        else:
            model, processor = load_clap(root, device=device)
            tokenizer = processor.tokenizer
        bank = text_bank(model, tokenizer, {'test': test}, device)
        metrics = evaluate(model, bank, paths, test, size, device, query_groups=groups)
        report[name] = metrics
        print(json.dumps({name: metrics}, allow_nan=False), flush=True)
        del bank
        if name == 'base':
            del model
    for axis in spec['steps']:
        if axis == 'general':
            continue
        rows = [r for r in test['triplets'] if r[3] == axis]
        if not rows:
            raise ValueError('No test rows for ' + axis)
        select_profile(model, root, axis)
        accuracy = evaluate_axis(model, paths, rows, size, device)
        report['specialists'][axis] = {'accuracy': accuracy, 'correct': round(accuracy * len(rows)),
                                       'comparisons': len(rows)}
        print(json.dumps({axis: report['specialists'][axis]}), flush=True)
    # Fixed routing by the requested attribute, never by the result of a comparison.
    routed = dict(report['general']['axes'])
    routed.update({a: v['accuracy'] for a, v in report['specialists'].items()})
    report['explicit_profile_macro'] = sum(routed.values()) / len(routed)
    atomic_json(run / 'test-results.json', report)
    return report


@torch.no_grad()
def verify_merged(cfg):
    """Replay validation after serialization, without reading any test examples."""
    from scripts.clap_data import load_prepared

    validate(cfg)
    size, device = cfg['batch_size'], cfg['device']
    root = Path(cfg['run_dir']) / 'merged'
    verify_files(root)
    spec = json.loads((root / 'profiles.json').read_text())
    paths, splits, data = load_prepared(cfg)
    if spec['data'] != data:
        raise ValueError('Prepared data changed after selection')
    val = splits['validation']
    model, processor = load_clap(root, device=device)
    bank = text_bank(model, processor.tokenizer, {'validation': val}, device)
    values = evaluate(model, bank, paths, val, size, device)
    reference = spec['validation']['general']
    result = {'general': values, 'profiles': {}}
    for axis in spec['steps']:
        if axis == 'general':
            continue
        select_profile(model, root, axis)
        rows = [r for r in val['triplets'] if r[3] == axis]
        result['profiles'][axis] = evaluate_axis(model, paths, rows, size, device)
    result['max_absolute_difference'] = max(
        abs(values['text_hit_at_5'] - reference['text_hit_at_5']),
        *(abs(v - reference['axes'][a]) for a, v in values['axes'].items()),
        *(abs(v - spec['validation']['profiles'][a]) for a, v in result['profiles'].items()))
    atomic_json(root.parent / 'validation-replay.json', result)
    return result

"""Continue the best CLAP adapter as independent, explicitly selected similarity profiles."""

import json
import math
import random
import signal
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from transformers import ClapFeatureExtractor, RobertaTokenizerFast

from scripts.clap_data import FILES, fingerprint, load_prepared
from scripts.clap_learning import attach, features, margin, merge
from scripts.clap_training import load_base, restore, save, validate
from scripts.coach_core.files import atomic_json, digest, read_rows


def load_parent(path, sha256, step, data, model_id):
    if digest(path) != sha256:
        raise ValueError('Parent checkpoint SHA-256 mismatch')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    state = saved['state']
    if (state['best_step'], state['data'], state['model']) != (step, data, model_id):
        raise ValueError('Parent best step, prepared data or model differs')
    if not saved.get('best') or not state.get('best'):
        raise ValueError('A validated best adapter is required')
    if any(not torch.isfinite(w).all() for w in saved['best'].values()):
        raise ValueError('Nonfinite parent weights')
    return saved['best'], state['best']


def sample_rows(rows, groups, count):
    # Mix empirical sampling with uniform facets to cover infrequent instruments.
    return [random.choice(random.choice(groups) if groups and random.random() < 0.5 else rows)
            for _ in range(count)]


@torch.no_grad()
def evaluate_axis(model, paths, rows, size, device):
    model.eval()
    ids = sorted({uid for row in rows for uid in row[:3]})
    vectors = {}
    for start in range(0, len(ids), size):
        batch = ids[start:start + size]
        audio = model.get_audio_features(input_features=features(paths, batch, device))
        vectors.update(zip(batch, audio.unbind()))
    diff = margin(torch.stack([vectors[i] for row in rows for i in row[:3]]))
    if not torch.isfinite(diff).all():
        raise ValueError('Nonfinite validation margins')
    return (diff > 0).float().mean().item()


def axis_data(cfg, splits):
    weights = cfg['focus_axes']
    if not weights or any(not isinstance(n, int) or not 1 <= n <= 16 for n in weights.values()):
        raise ValueError('Choose positive integer focus weights between 1 and 16')
    train, val = {}, {}
    for axis in weights:
        if not axis.isidentifier() or axis == 'general':
            raise ValueError('Invalid profile name')
        train[axis] = [r for r in splits['train']['triplets'] if r[-1] == axis]
        val[axis] = [r for r in splits['validation']['triplets'] if r[-1] == axis]
        if not train[axis] or not val[axis]:
            raise ValueError(f'No train or validation triplets for {axis}')
    facets = {axis: defaultdict(list) for axis in weights}
    for r in read_rows(Path(cfg['dataset']) / FILES[2]):
        if r['split'] == 'train' and r['axis'] in weights and r.get('facet'):
            facets[r['axis']][r['facet']].append([r['anchor'], r['positive'], r['negative'], r['axis']])
    return train, val, {axis: list(groups.values()) for axis, groups in facets.items()}


def audio_branch(cfg, weights):
    model = load_base(cfg)
    # No text calls in this phase. Export restores the original text tower.
    model.text_model = model.text_projection = None
    modules = attach(model, cfg['lora_rank'])
    model.to(cfg['device']).eval()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    restore(weights, params)
    return model, modules, params


def export_profiles(run, cfg, state, parent, best):
    dest = run / 'candidate'
    summary = {k: state[k] for k in ('model', 'data', 'parent_sha256', 'parent_step', 'step',
                                     'baseline', 'best', 'best_steps', 'updates')}
    summary.update(revision=cfg['revision'], test_evaluated=False,
                   selection='Each named axis uses its own best validation accuracy including step zero.',
                   general='Unmodified parent LoRA', metric='strict cosine triplet accuracy')
    if dest.exists():
        if json.loads((dest / 'profiles.json').read_text()) != summary:
            raise FileExistsError('Refusing to overwrite an unrelated candidate')
        return
    with TemporaryDirectory(dir=run) as tmp:
        root = Path(tmp)
        tokenizer = RobertaTokenizerFast.from_pretrained(cfg['model_dir'], local_files_only=True)
        extractor = ClapFeatureExtractor.from_pretrained(cfg['model_dir'], local_files_only=True)
        hashes = {}
        for axis, weights in {'general': parent, **best}.items():
            folder = root / axis
            model = load_base(cfg)
            modules = attach(model, cfg['lora_rank'])
            restore(weights, {k: p for k, p in model.named_parameters() if p.requires_grad})
            merge(model, modules).save_pretrained(folder, safe_serialization=True)
            tokenizer.save_pretrained(folder)
            extractor.save_pretrained(folder)
            hashes[axis] = digest(folder / 'model.safetensors')
            del model, modules
        atomic_json(root / 'profiles.json', summary)
        atomic_json(root / 'sha256.json', hashes)
        root.rename(dest)


def train_focus(cfg, resume):
    validate(cfg)
    run, device = Path(cfg['run_dir']), cfg['device']
    path = run / 'checkpoint.pt'
    if path.exists() != resume or (not resume and (run / 'candidate').exists()):
        raise ValueError('Use a new run directory or resume an existing focus checkpoint')
    paths, splits, data = load_prepared(cfg)
    parent, parent_metrics = load_parent(Path(cfg['focus_checkpoint']), cfg['focus_sha256'],
                                         cfg['focus_step'], data, cfg['model'])
    signature = fingerprint({'recipe': cfg, 'data': data})
    train, val, groups = axis_data(cfg, splits)
    schedule = [a for a, n in cfg['focus_axes'].items() for _ in range(n)]
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = True
    teacher, _, _ = audio_branch(cfg, parent)
    teacher.requires_grad_(False).eval()
    branches = {a: audio_branch(cfg, parent) for a in train}
    opts = {a: torch.optim.AdamW(params.values(), lr=cfg['learning_rate'], weight_decay=0.01)
            for a, (_, _, params) in branches.items()}
    stopped = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopped.append(True))

    def measure():
        return {a: evaluate_axis(branches[a][0], paths, rows, cfg['batch_size'], device)
                for a, rows in val.items()}

    def snapshot(a):
        return {name: p.detach().cpu().clone() for name, p in branches[a][2].items()}

    if resume:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['signature'] != signature:
            raise ValueError('Focus run recipe or data changed')
        state, best = saved['state'], saved['best']
        for a in train:
            restore(saved['weights'][a], branches[a][2])
            opts[a].load_state_dict(saved['optimizer'][a])
        random.setstate(saved['random'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    else:
        baseline = measure()
        for a in train:
            if abs(baseline[a] - parent_metrics['axes'][a]) > 1e-6:
                raise ValueError(f'Parent validation does not reproduce for {a}')
        best = {a: snapshot(a) for a in train}
        state = {'model': cfg['model'], 'device': torch.cuda.get_device_name(0),
                 'data': data, 'parent_sha256': cfg['focus_sha256'], 'parent_step': cfg['focus_step'],
                 'baseline': baseline, 'best': dict(baseline), 'best_steps': dict.fromkeys(train, 0),
                 'updates': dict.fromkeys(train, 0), 'budget': cfg['max_seconds'],
                 'validation_counts': {a: len(rows) for a, rows in val.items()},
                 'step': 0, 'elapsed': 0., 'last_eval': 0., 'validation_step': 0}
        print(json.dumps({'parent_step': state['parent_step'], 'reproduced': baseline}), flush=True)

    previous, start = state['elapsed'], time.monotonic()
    state.setdefault('started_at', time.time())
    state.update(status='training', deadline=time.time() + max(0, cfg['max_seconds'] - previous))
    last_save, last_log = previous, -1e9

    def elapsed():
        return previous + time.monotonic() - start

    def checkpoint():
        state.update(elapsed=elapsed(), updated_at=time.time(), checkpoint_step=state['step'])
        save(path, {'signature': signature, 'state': state, 'best': best,
                    'weights': {a: snapshot(a) for a in train},
                    'optimizer': {a: opt.state_dict() for a, opt in opts.items()},
                    'random': random.getstate(), 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state()})
        atomic_json(run / 'run_state.json', state)

    def assess():
        scores = measure()
        for a, accuracy in scores.items():
            if accuracy > state['best'][a]:
                best[a] = snapshot(a)
                state['best'][a] = accuracy
                state['best_steps'][a] = state['step']
        state.update(last_validation=scores, last_eval=elapsed(), validation_step=state['step'])
        record = {'step': state['step'], 'elapsed': elapsed(), 'validation': scores,
                  'best_steps': state['best_steps']}
        with (run / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
        print(json.dumps(record), flush=True)

    while not stopped and elapsed() < cfg['max_seconds'] and state['step'] < cfg['max_steps']:
        a = schedule[state['step'] % len(schedule)]
        model, modules, params = branches[a]
        opt = opts[a]
        warmup = min(1., (state['updates'][a] + 1) / max(1, cfg['warmup_steps']))
        decay = 0.55 + 0.45 * math.cos(math.pi * min(1., elapsed() / cfg['max_seconds']))
        lr = cfg['learning_rate'] * warmup * decay
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        rows = sample_rows(train[a], groups[a], cfg['batch_size'] // 3)
        x = features(paths, [i for r in rows for i in r[:3]], device, augment=True)
        with torch.no_grad():
            reference = teacher.get_audio_features(input_features=x)
        for branch in modules.values():
            branch.train()
        audio = model.get_audio_features(input_features=x)
        rank = F.softplus(10 * (0.03 - margin(audio))).mean()
        drift = 1 - (reference * audio).sum(1).mean()
        loss = rank + 0.5 * drift
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite focus loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
        opt.step()
        state['updates'][a] += 1
        state.update(step=state['step'] + 1, elapsed=elapsed(), loss=loss.item(), axis=a,
                     learning_rate=lr, peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
        due = elapsed() - state['last_eval'] >= cfg['eval_seconds']
        if due:
            assess()
        if due or state['step'] <= len(schedule) or elapsed() - last_save >= cfg['save_seconds']:
            checkpoint()
            last_save = elapsed()
        if state['step'] <= len(schedule) or elapsed() - last_log >= 30:
            state['updated_at'] = time.time()
            atomic_json(run / 'run_state.json', state)
            print(json.dumps({k: state[k] for k in ('step', 'axis', 'updates', 'loss', 'elapsed',
                                                    'peak_cuda_mib', 'deadline')}), flush=True)
            last_log = elapsed()
    if stopped and elapsed() < cfg['max_seconds'] and state['step'] < cfg['max_steps']:
        state['status'] = 'paused'
        checkpoint()
        return state
    if not all(state['updates'].values()):
        raise RuntimeError('Budget ended before every profile completed an update')
    if state['validation_step'] != state['step']:
        assess()
    state['status'] = 'exporting'
    checkpoint()
    export_profiles(run, cfg, state, parent, best)
    state.update(status='completed', updated_at=time.time())
    atomic_json(run / 'run_state.json', state)
    return state

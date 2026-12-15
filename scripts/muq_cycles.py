"""A fixed ten-cycle comparison, always restarting from the validation winner."""

import json
from types import SimpleNamespace

import torch

from scripts.coach_core.files import atomic_json, digest
from scripts.muq_data import read_banks
from scripts.muq_merge import _read_adapter
from scripts.muq_train import _atomic, _exclusive, _key, _utc, evaluate, train


# Names and selection rules are fixed before any validation or test run.
STRATEGIES = (
    dict(name='conservative', lr=8e-6, trust=25.),
    dict(name='captions', lr=1.5e-5, trust=15., tags=0.),
    dict(name='tag-balance', lr=1.8e-5, trust=18., tags=1.),
    dict(name='subspace', lr=1.5e-5, trust=20., mask=.45),
    dict(name='soft-ranking', lr=2e-5, trust=10., scale=16., mask=.1),
    dict(name='hard-ranking', lr=1.2e-5, trust=22., scale=72., mask=.15),
    dict(name='output-only', lr=1.6e-5, trust=12., freeze_down=True, mask=.05),
    dict(name='tag-transfer', lr=1.5e-5, trust=15., caption=0., tags=1., mask=.1),
    dict(name='base-anchor', lr=2e-5, trust=6., anchor=22., tags=.1),
    dict(name='fine-polish', lr=3e-6, trust=45., mask=.08, tags=.15),
)


def _copy_verified(src, path, sha):
    raw = src.read_bytes()
    import hashlib
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('MuQ adapter changed during selection')
    _atomic(path, lambda handle: handle.write(raw))


def _verify(path, validation, provenance, device):
    down, up, info = _read_adapter(path)
    if any(info[k] != v for k, v in provenance.items()):
        raise ValueError('MuQ adapter input bank hashes differ')
    return info, evaluate(validation, (down.to(device), up.to(device)))


def cycles(args):
    if args.seconds < 1:
        raise ValueError('Cycle duration must be positive')
    with _exclusive(args.run_dir, args.resume):
        return _run(args)


def _run(args):
    root, device = args.run_dir, args.device
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    training, val = read_banks(args.banks, device)
    provenance = dict(train_sha256=training.sha256, validation_sha256=val.sha256)
    del training
    adapter = args.from_adapter
    info, scores = _verify(adapter, val, provenance, device)
    config = dict(**provenance, seconds=args.seconds, seed=args.seed, device=device,
                  start_sha256=info['adapter_sha256'], strategies=list(STRATEGIES))
    config_path = root / 'cycles.json'
    if args.resume:
        if json.loads(config_path.read_text()) != config:
            raise ValueError('Changed cycle settings, banks or initial adapter')
    else:
        atomic_json(config_path, config)
    summary = dict(start=scores, start_step=info['step'], cycles=[], best=scores,
                   best_cycle=0, best_step=info['step'], best_sha256=info['adapter_sha256'])
    for index, policy in enumerate(STRATEGIES, 1):
        folder = root / f'cycle-{index:02d}'
        sha = summary['best_sha256']
        _copy_verified(adapter, root / 'best.npz', sha)
        state_path = folder / 'status.json'
        old = json.loads(state_path.read_text()) if state_path.exists() else {}
        options = SimpleNamespace(
            banks=args.banks, run_dir=folder, device=device, rank=info['rank'],
            seconds=args.seconds, seed=args.seed + index - 1, learning_rate=policy['lr'],
            accumulation=64, eval_seconds=15, save_seconds=15,
            policy=policy, start_adapter=adapter, start_sha256=sha,
            resume=args.resume and (folder / 'checkpoint.pt').exists())
        if old.get('status') == 'complete':
            recipe = json.loads((folder / 'recipe.json').read_text())
            if (not args.resume or recipe.get('start_sha256') != sha or recipe.get('policy') != policy
                    or old['elapsed_seconds'] < args.seconds):
                raise ValueError('Unverified completed MuQ cycle')
            result = old
        else:
            atomic_json(root / 'status.json', dict(summary, status='running', current_cycle=index,
                                                    strategy=policy['name'], updated_at=_utc()))
            result = train(options)
        if result['baseline'] != summary['best']:
            raise ValueError('Cycle did not start at the expected winner')
        if result['status'] != 'complete':
            paused = dict(summary, status='paused', current_cycle=index, updated_at=_utc())
            atomic_json(root / 'status.json', paused)
            return paused
        child = folder / 'best.npz'
        saved, metrics = _verify(child, val, provenance, device)
        if metrics != result['best'] or saved['step'] != result['best_step']:
            raise ValueError('Replayed validation differs from cycle results')
        promoted = _key(metrics) > _key(summary['best'])
        if promoted:
            adapter = child
            summary.update(best_cycle=index, best=metrics, best_step=result['best_step'],
                           best_sha256=saved['adapter_sha256'])
            _copy_verified(child, root / 'best.npz', summary['best_sha256'])
        summary['cycles'].append(dict(
            cycle=index, strategy=policy['name'], seconds=result['elapsed_seconds'],
            start_sha256=sha, steps=result['step'], start=result['baseline'], final=result['validation'],
            candidate=result['best_trained'], candidate_step=result['best_trained_step'],
            promoted=promoted, winner_sha256=summary['best_sha256']))
        atomic_json(root / 'summary.json', summary)
    complete = dict(summary, status='complete', updated_at=_utc())
    atomic_json(root / 'status.json', complete)
    return complete

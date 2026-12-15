"""Fit a low-rank update to the frozen MuQ-MuLan text projection on SBS."""

import json
import math
import os
import signal
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from scripts.coach_core.files import atomic_json
from scripts.muq_data import IDENTITY, KIND, read_banks


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


@contextmanager
def _exclusive(root, resume):
    import fcntl
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / '.training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not resume and any(p.name != '.training.lock' for p in root.iterdir()):
            raise FileExistsError('Refusing to overwrite an existing MuQ run')
        yield


def _atomic(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _export(path, params, step, provenance):
    down, up = (p.detach().cpu().numpy() for p in params)
    if not np.isfinite(down).all() or not np.isfinite(up).all():
        raise ValueError('Non-finite MuQ adapter factors')
    _atomic(path, lambda handle: np.savez(
        handle, **IDENTITY, kind=KIND, down=down, up=up, step=step, **provenance))


def project(x, params):
    down, up = params
    return F.normalize(x + (x @ down) @ up, dim=-1)


@torch.no_grad()
def evaluate(bank, params):
    scores = project(bank.text, params) @ bank.audio.T
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite validation scores')
    order = scores.argsort(dim=1, descending=True, stable=True)
    ranks = 1 + (order == bank.targets[:, None]).int().argmax(dim=1)
    return {**{f'hits_at_{k}': int((ranks <= k).sum()) for k in (1, 5, 10)},
            'queries': len(ranks), 'gallery': len(bank.audio),
            'mrr': ranks.double().reciprocal().mean().item()}


def _key(scores):
    return scores['hits_at_5'], scores['mrr']


def _labels(bank):
    # With broad tags, all known matching recordings share the target mass.
    labels = bank.audio.new_zeros((len(bank.auxiliary), len(bank.audio)))
    labels[bank.edges[0], bank.edges[1]] = 1
    return labels / labels.sum(1, keepdim=True)


def _objective(bank, tags, params, views=8, queries=64, *, policy=None, parent=None):
    """Sample shared subspaces to regularize ranking across a small caption set."""
    policy = policy or {}
    device = bank.text.device
    i = torch.randint(len(bank.text), (queries,), device=device)
    j = torch.randint(len(bank.auxiliary), (queries,), device=device)
    text = torch.cat((bank.text[i], bank.auxiliary[j]))
    fitted = project(text, params)
    # Share each coordinate mask between query and gallery, keeping view 0 intact.
    mask = (torch.rand(views, 1, 512, device=device) >= policy.get('mask', .2)).float()
    mask[0].fill_(1)
    audio = F.normalize(mask * bank.audio, dim=-1).transpose(1, 2)
    logits = (F.normalize(mask * fitted, dim=-1) @ audio) * policy.get('scale', 40)
    log_probs = logits.log_softmax(-1)
    captions, auxiliary = log_probs.split(queries, dim=1)
    caption_loss = -captions.gather(2, bank.targets[i][None, :, None].expand(views, -1, 1)).mean()
    tag_loss = -(auxiliary * tags[j]).sum(-1).mean()
    # Keep the query close to the frozen encoder. Audio features never change.
    anchor = (fitted - text).square().sum(-1).mean()
    loss = (policy.get('caption', 1.) * caption_loss + policy.get('tags', .25) * tag_loss
            + policy.get('anchor', 3.) * anchor)
    if parent is not None:
        loss = loss + policy['trust'] * (fitted - project(text, parent)).square().sum(-1).mean()
    return loss


def train(args):
    if (not 1 <= args.rank <= 128 or not 0 < args.learning_rate <= .1
            or min(args.seconds, args.eval_seconds, args.save_seconds, args.accumulation) < 1):
        raise ValueError('Invalid MuQ duration, interval, rank or learning rate')
    with _exclusive(args.run_dir, args.resume):
        request = []
        previous = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda signum, frame: request.append(signum))
        try:
            return _fit(args, request)
        finally:
            for sig, old in previous.items():
                signal.signal(sig, old)


def _fit(args, request):
    root, device = args.run_dir, args.device
    torch.manual_seed(args.seed)
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    training, validation = read_banks(args.banks, device)
    provenance = dict(train_sha256=training.sha256, validation_sha256=validation.sha256)
    recipe = {k: getattr(args, k) for k in ('seconds', 'seed', 'rank', 'learning_rate', 'accumulation',
                                           'eval_seconds', 'save_seconds', 'device')}
    recipe.update(IDENTITY, kind=KIND, **provenance, objective='caption-tag-subspace-v1')
    parent = None
    if hasattr(args, 'policy'):
        from scripts.muq_merge import _read_adapter
        start_down, start_up, info = _read_adapter(args.start_adapter)
        if (info['adapter_sha256'] != args.start_sha256 or info['rank'] != args.rank
                or any(info[k] != v for k, v in provenance.items())):
            raise ValueError('MuQ starting weights do not match the selected banks or adapter')
        parent = (start_down.to(device), start_up.to(device))
        recipe.update(start_sha256=info['adapter_sha256'], policy=args.policy,
                      objective='caption-tag-cycles-v1')
    labels = _labels(training)
    down = torch.nn.Parameter(torch.randn(512, args.rank, device=device) / math.sqrt(512))
    up = torch.nn.Parameter(torch.zeros(args.rank, 512, device=device))
    params = (down, up)
    if parent is not None:
        with torch.no_grad():
            down.copy_(parent[0])
            up.copy_(parent[1])
        if args.policy.get('freeze_down'):
            down.requires_grad_(False)
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=.05)
    baseline = evaluate(validation, params)
    last = best = baseline
    step = best_step = 0
    candidate, candidate_step, candidate_params = None, None, None
    elapsed = previous_elapsed = 0.
    started_at = _utc()
    checkpoint = root / 'checkpoint.pt'
    best_params = [p.detach().cpu().clone() for p in params]
    if args.resume:
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state['recipe'] != recipe or state['baseline'] != baseline:
            raise ValueError('Changed MuQ settings, inputs or baseline on resume')
        previous_elapsed = state['elapsed']
        if previous_elapsed >= args.seconds or state['status'] == 'complete':
            raise ValueError('The MuQ training budget has already been consumed')
        step, best_step = state['step'], state['best_step']
        started_at = state['started_at']
        best, last, best_params = state['best'], state['last'], state['best_params']
        candidate, candidate_step = state['candidate'], state['candidate_step']
        candidate_params = state['candidate_params']
        with torch.no_grad():
            for p, saved in zip(params, state['params'], strict=True):
                p.copy_(saved)
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'])
    else:
        atomic_json(root / 'recipe.json', recipe)

    def report(status):
        return dict(status=status, started_at=started_at, updated_at=_utc(), device=device,
                    seconds=args.seconds, elapsed_seconds=round(elapsed, 3), step=step,
                    training_queries=len(training.text), training_gallery=len(training.audio),
                    auxiliary_queries=len(training.auxiliary), auxiliary_pairs=training.edges.shape[1],
                    parameters=sum(p.numel() for p in params if p.requires_grad), loss=loss_value,
                    baseline=baseline, validation=last, best=best, best_step=best_step,
                    best_trained=candidate, best_trained_step=candidate_step)

    def save(status):
        data = dict(recipe=recipe, params=[p.detach().cpu() for p in params],
                    optimizer=optimizer.state_dict(), best_params=best_params,
                    started_at=started_at, elapsed=elapsed, step=step, best_step=best_step,
                    best=best, baseline=baseline, last=last, status=status,
                    candidate=candidate, candidate_step=candidate_step, candidate_params=candidate_params,
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if device == 'cuda' else None)
        _atomic(checkpoint, lambda stream: torch.save(data, stream))
        _export(root / 'last.npz', params, step, provenance)
        _export(root / 'best.npz', best_params, best_step, provenance)
        if candidate_params is not None:
            _export(root / 'best-trained.npz', candidate_params, candidate_step, provenance)
        atomic_json(root / 'status.json', report(status))

    elapsed = previous_elapsed
    loss_value = None
    save('running')
    print(json.dumps(report('running')), file=sys.stderr, flush=True)
    start = time.monotonic()
    next_eval = (math.floor(previous_elapsed / args.eval_seconds) + 1) * args.eval_seconds
    next_save = elapsed + args.save_seconds
    next_progress = elapsed + 10
    # Extra checks catch useful early updates before a small split saturates.
    while not request and elapsed < args.seconds:
        warmup = min(1., (step + 1) / 100)
        decay = .55 + .45 * math.cos(math.pi * elapsed / args.seconds)
        optimizer.param_groups[0]['lr'] = args.learning_rate * warmup * decay
        optimizer.zero_grad(set_to_none=True)
        # Average multiple independent masks and query samples per update.
        running_loss = down.new_zeros(())
        for micro in range(args.accumulation):
            if parent is None:
                loss = _objective(training, labels, params)
            else:
                loss = _objective(training, labels, params, policy=args.policy, parent=parent)
            (loss / args.accumulation).backward()
            running_loss += loss.detach()
            if request or time.monotonic() - start + previous_elapsed >= args.seconds:
                break
        if micro + 1 < args.accumulation:
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(args.accumulation / (micro + 1))
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        loss_value = running_loss.item() / (micro + 1)
        if not math.isfinite(loss_value):
            raise ValueError('Non-finite MuQ loss')
        step += 1
        elapsed = previous_elapsed + time.monotonic() - start
        due = step in (10, 100, 500, 2000) or elapsed >= next_eval
        finished = bool(request) or elapsed >= args.seconds
        if due or finished:
            last = evaluate(validation, params)
            if candidate is None or _key(last) > _key(candidate):
                candidate, candidate_step = last, step
                candidate_params = [p.detach().cpu().clone() for p in params]
            if _key(last) > _key(best):
                best, best_step = last, step
                best_params = candidate_params
            if elapsed >= next_eval:
                next_eval += args.eval_seconds
            with (root / 'validation.jsonl').open('a') as stream:
                print(json.dumps(report('validating'), allow_nan=False), file=stream)
            print(json.dumps(report('validating')), file=sys.stderr, flush=True)
        if not finished and (due or elapsed >= next_save or step == 1):
            save('running')
            next_save = elapsed + args.save_seconds
        elif elapsed >= next_progress:
            atomic_json(root / 'status.json', report('running'))
            next_progress = elapsed + 10
        elapsed = previous_elapsed + time.monotonic() - start
    status = 'complete' if elapsed >= args.seconds else 'paused'
    save(status)
    return report(status)

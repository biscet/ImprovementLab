"""Bounded CLAP training and validation with resumable low-rank updates."""

import json
import math
import random
import signal
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import ClapFeatureExtractor, ClapModel, RobertaTokenizerFast

from scripts.clap_data import fingerprint, load_prepared
from scripts.clap_learning import Objective, attach, evaluate, merge, text_bank
from scripts.coach_core.files import atomic_json, digest


def validate(cfg):
    if cfg['device'] != 'cuda:0' or cfg['dtype'] != 'float32':
        raise ValueError('This recipe requires cuda:0 and float32')
    if cfg['batch_size'] < 3 or cfg['gradient_accumulation_steps'] != 1:
        raise ValueError('Use at least three examples and one microbatch per step')
    for key in ('learning_rate', 'max_seconds', 'eval_seconds', 'save_seconds'):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'Invalid positive setting: {key}')
    if not isinstance(cfg['warmup_steps'], int) or cfg['warmup_steps'] < 0:
        raise ValueError('Invalid warmup_steps')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Select exactly one CUDA device with CUDA_VISIBLE_DEVICES')


def save(path, data):
    temporary = path.with_suffix('.tmp')
    torch.save(data, temporary)
    temporary.chmod(0o600)
    temporary.replace(path)


def restore(weights, parameters):
    if weights.keys() != parameters.keys():
        raise ValueError('Checkpoint targets differ from the current model')
    with torch.no_grad():
        for name, p in parameters.items():
            w = weights[name]
            if w.shape != p.shape or not torch.isfinite(w).all():
                raise ValueError('Invalid checkpoint weights')
            p.copy_(w)


def export(run, model, modules, tokenizer, cfg, state):
    destination = run / 'candidate'
    receipt = {'task': 'audio', 'model': cfg['model'], 'revision': cfg['revision'],
               'steps': state['step'], 'elapsed_seconds': state['elapsed'],
               'base_sha256': cfg['weights_sha256'], 'data_fingerprint': state['data'],
               'best_step': state['best_step'], 'best': state['best'], 'baseline': state['baseline'],
               'method': 'LoRA on CLAP audio attention and projection, merged for inference',
               'selection': 'mean of validation text hit@5 and macro triplet accuracy',
               'test_evaluated': False}
    if destination.exists():
        if json.loads((destination / 'training_summary.json').read_text()) != receipt:
            raise FileExistsError('Refusing to overwrite an existing candidate')
        return
    with TemporaryDirectory(dir=run) as tmp:
        merged = merge(model, modules)
        merged.save_pretrained(tmp, safe_serialization=True)
        tokenizer.save_pretrained(tmp)
        ClapFeatureExtractor.from_pretrained(cfg['model_dir'], local_files_only=True).save_pretrained(tmp)
        atomic_json(Path(tmp) / 'training_summary.json', receipt)
        Path(tmp).rename(destination)


def load_base(cfg):
    model, report = ClapModel.from_pretrained(cfg['model_dir'], local_files_only=True,
                                             weights_only=True, use_safetensors=False,
                                             output_loading_info=True)
    if any(report.values()):
        raise ValueError('Base CLAP loading mismatch: ' + str(report)[:500])
    return model.eval()


def train(cfg, resume):
    validate(cfg)
    device, run = cfg['device'], Path(cfg['run_dir'])
    path = run / 'checkpoint.pt'
    if path.exists() != resume:
        raise ValueError('Existing checkpoint requires --resume. Fresh runs require a new directory.')
    if not resume and (run / 'candidate').exists():
        raise FileExistsError('Existing candidate. Choose a new run directory.')
    paths, splits, data = load_prepared(cfg)
    signature = fingerprint({'recipe': cfg, 'data': data})
    random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_base(cfg)
    tokenizer = RobertaTokenizerFast.from_pretrained(cfg['model_dir'], local_files_only=True)
    modules = attach(model, cfg['lora_rank'])
    model.to(device).eval()
    parameters = {k: v for k, v in model.named_parameters() if v.requires_grad}
    optimizer = torch.optim.AdamW(parameters.values(), lr=cfg['learning_rate'], weight_decay=0.01)
    stopping = []
    signal.signal(signal.SIGTERM, lambda *_: stopping.append(True))
    signal.signal(signal.SIGINT, lambda *_: stopping.append(True))
    state = {'step': 0, 'elapsed': 0., 'best': None, 'best_step': None, 'budget': cfg['max_seconds'],
             'device': torch.cuda.get_device_name(0), 'data': data, 'model': cfg['model'],
             'trainable': sum(p.numel() for p in parameters.values()), 'last_eval': 0.}
    best = None
    if resume:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['signature'] != signature:
            raise ValueError('Run recipe or data changed on resume')
        state, best = saved['state'], saved['best']
        restore(saved['weights'], parameters)
        optimizer.load_state_dict(saved['optimizer'])
        random.setstate(saved['random'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        del saved
    # A periodic checkpoint may cross the budget just before final validation.
    exhausted = state['step'] >= cfg['max_steps'] or state['elapsed'] >= cfg['max_seconds']
    if exhausted and best and state.get('validation_step') == state['step']:
        restore(best, parameters)
        export(run, model, modules, tokenizer, cfg, state)
        state.update(status='completed', updated_at=time.time(),
                     candidate_sha256=digest(run / 'candidate' / 'model.safetensors'))
        atomic_json(run / 'run_state.json', state)
        return state
    state['status'] = 'initializing'
    atomic_json(run / 'run_state.json', state)
    bank = text_bank(model, tokenizer, splits, device)
    model.text_model.cpu()
    model.text_projection.cpu()
    torch.cuda.empty_cache()
    objective = Objective(model, modules, bank, paths, splits['train'], cfg['batch_size'], device)

    def metrics():
        return evaluate(model, bank, paths, splits['validation'], cfg['batch_size'], device)

    if not resume:
        state['baseline'] = metrics()
        print(json.dumps({'baseline': state['baseline']}), flush=True)
    previous = state['elapsed']
    start = time.monotonic()
    state['started_at'] = state.get('started_at', time.time())
    if not exhausted:
        state['deadline'] = time.time() + cfg['max_seconds'] - previous
    state['status'] = 'training'
    last_save, last_log = previous, -1e9

    def elapsed():
        return previous + time.monotonic() - start

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in parameters.items()}

    def checkpoint():
        state['elapsed'] = elapsed()
        state['checkpoint_step'] = state['step']
        state['updated_at'] = time.time()
        save(path, {'signature': signature, 'weights': snapshot(), 'best': best,
                    'optimizer': optimizer.state_dict(), 'state': state,
                    'random': random.getstate(), 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state()})
        atomic_json(run / 'run_state.json', state)

    def assess():
        nonlocal best
        values = metrics()
        if best is None or values['score'] > state['best']['score']:
            best = snapshot()
            state.update(best=values, best_step=state['step'])
        state.update(last_validation=values, last_eval=elapsed(), validation_step=state['step'])
        record = {'step': state['step'], 'elapsed': elapsed(), 'validation': values}
        with (run / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
        print(json.dumps(record), flush=True)

    while not stopping and state['step'] < cfg['max_steps'] and elapsed() < cfg['max_seconds']:
        step = state['step']
        warmup = min(1., (step + 1) / max(1, cfg['warmup_steps']))
        decay = 0.55 + 0.45 * math.cos(math.pi * min(1., elapsed() / cfg['max_seconds']))
        lr = cfg['learning_rate'] * warmup * decay
        optimizer.param_groups[0]['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = objective(step)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1., error_if_nonfinite=True)
        if not norm.isfinite():
            raise RuntimeError('Nonfinite gradient norm')
        optimizer.step()
        state.update(step=step + 1, elapsed=elapsed(), loss=loss.item(), learning_rate=lr,
                     peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
        due = elapsed() - state['last_eval'] >= cfg['eval_seconds']
        if due:
            assess()
        if due or step == 0 or elapsed() - last_save >= cfg['save_seconds']:
            checkpoint()
            last_save = elapsed()
        if elapsed() - last_log >= 30 or step < 3:
            state['updated_at'] = time.time()
            atomic_json(run / 'run_state.json', state)
            print(json.dumps({k: state[k] for k in ('step', 'loss', 'elapsed', 'peak_cuda_mib',
                                                    'learning_rate', 'deadline')}), flush=True)
            last_log = elapsed()
    if stopping and elapsed() < cfg['max_seconds'] and state['step'] < cfg['max_steps']:
        state['status'] = 'paused'
        checkpoint()
        return state
    if not state['step']:
        raise RuntimeError('No optimizer updates')
    if not best or state.get('validation_step') != state['step']:
        assess()
    state['status'] = 'exporting'
    checkpoint()
    restore(best, parameters)
    export(run, model, modules, tokenizer, cfg, state)
    state.update(status='completed', updated_at=time.time(),
                 candidate_sha256=digest(run / 'candidate' / 'model.safetensors'))
    atomic_json(run / 'run_state.json', state)
    return state

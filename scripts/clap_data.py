"""Private, resumable preparation of the two supervised SBS splits for CLAP."""

import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.coach_core.files import atomic_json, digest, read_rows
from scripts.multimodal.configuration import load_config

SPLITS = ('train', 'validation')
FILES = ('library.jsonl', 'profiles/text_pairs.jsonl', 'profiles/audio_triplets.jsonl',
         'profiles/clap.json')
BASE = ('config.json', 'preprocessor_config.json', 'vocab.json', 'merges.txt',
        'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'pytorch_model.bin')
CACHE_VERSION = 1


def examples(root):
    library, hashes = {}, {}
    for item in read_rows(root / FILES[0]):
        uid, split, sha = item['id'], item['split'], item['sha256']
        if uid in library or split not in (*SPLITS, 'test'):
            raise ValueError('Duplicate item ID or invalid split')
        if hashes.setdefault(sha, split) != split:
            raise ValueError('Identical audio across splits')
        library[uid] = item
    splits = {s: {'pairs': [], 'triplets': []} for s in SPLITS}
    used = set()
    for filename, kind in zip(FILES[1:3], ('pairs', 'triplets')):
        for row in read_rows(root / filename):
            split = row['split']
            if split == 'test':
                continue
            keys = ('item_id',) if kind == 'pairs' else ('anchor', 'positive', 'negative')
            ids = [row[k] for k in keys]
            if (split not in splits or len(set(ids)) != len(ids)
                    or any(library.get(i, {}).get('split') != split for i in ids)):
                raise ValueError('Missing, duplicate or cross-split audio in ' + filename)
            label = row['text' if kind == 'pairs' else 'axis'].strip()
            if not label:
                raise ValueError('Empty training label')
            used.update(ids)
            splits[split][kind].append([*ids, label])
    if not all(v for part in splits.values() for v in part.values()):
        raise ValueError('Expected pairs and triplets for both train and validation')
    return {i: library[i] for i in sorted(used)}, splits


def identity(cfg):
    root, base = Path(cfg['dataset']), Path(cfg['model_dir'])
    card = json.loads((root / FILES[3]).read_text())
    if (card['id'], card['revision']) != (cfg['model'], cfg['revision']):
        raise ValueError('SBS CLAP profile and pinned model differ')
    files = {f: digest(root / f) for f in FILES}
    model = {f: digest(base / f) for f in BASE}
    if model['pytorch_model.bin'] != cfg['weights_sha256']:
        raise ValueError('Base weights differ from pinned SHA-256')
    return {'version': CACHE_VERSION, 'dataset': files, 'base': model}


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def init_worker(model_dir):
    global extractor
    from transformers import ClapFeatureExtractor
    extractor = ClapFeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    if (extractor.sampling_rate, extractor.nb_max_samples, extractor.truncation,
            extractor.padding) != (48000, 480000, 'rand_trunc', 'repeatpad'):
        raise ValueError('Expected unfused 48 kHz CLAP with ten-second repeatpad')


def cache_one(args):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    root, cache, item = args
    source = (root / item['path']).resolve()
    if not source.is_relative_to(root) or digest(source) != item['sha256']:
        raise ValueError('Invalid source path or SHA-256 for ' + item['id'])
    dst = cache / (item['sha256'] + '.npy')
    if not dst.exists():
        samples, rate = sf.read(source, dtype='float32', always_2d=True)
        wave = samples.mean(axis=1)
        if not len(wave) or not np.isfinite(wave).all():
            raise ValueError('Invalid waveform for ' + item['id'])
        if rate != 48000:
            g = math.gcd(rate, 48000)
            wave = resample_poly(wave, 48000 // g, rate // g)
        excess = max(0, len(wave) - 480000)
        starts = [excess // 2]
        if item['split'] == 'train' and excess >= 96000:
            starts.extend([0, excess])
        features = [extractor(wave[s:s + 480000], sampling_rate=48000,
                              return_tensors='np')['input_features'][0] for s in starts]
        mel = np.stack(features).astype(np.float16)
        if mel.shape[1:] != (1, 1001, 64) or not np.isfinite(mel).all():
            raise ValueError('Unexpected CLAP features for ' + item['id'])
        temporary = dst.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.save(stream, mel, allow_pickle=False)
        temporary.replace(dst)
    return dst.name, digest(dst)


def prepare(cfg, workers):
    if not 1 <= workers <= 32:
        raise ValueError('Choose between 1 and 32 preparation workers')
    run = Path(cfg['run_dir'])
    root = Path(cfg['dataset'])
    stamp = identity(cfg)
    cache = run / ('features-' + fingerprint(stamp)[:16])
    cache.mkdir(exist_ok=True)
    library, splits = examples(root)
    counts = {s: {k: len(v) for k, v in rows.items()} for s, rows in splits.items()}
    manifest = run / 'prepared.json'
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old['identity'] != stamp:
            raise ValueError('Dataset or base changed. Choose a new run directory.')
    print(json.dumps({'preparing': len(library), 'rows': counts}), flush=True)
    jobs = ((root, cache, item) for item in library.values())
    entries = {}
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(cfg['model_dir'],)) as pool:
        for i, (name, sha) in enumerate(pool.map(cache_one, jobs, chunksize=8), 1):
            entries[name] = sha
            if i % 250 == 0:
                print(json.dumps({'checked': i, 'total': len(library)}), flush=True)
    result = {'identity': stamp, 'cache': cache.name, 'files': entries, 'counts': counts}
    if manifest.exists() and old != result:
        raise ValueError('Existing cache changed. Verify files before continuing.')
    atomic_json(manifest, result)
    return {'prepared': len(library), 'counts': counts}


def load_prepared(cfg):
    run = Path(cfg['run_dir'])
    meta = json.loads((run / 'prepared.json').read_text())
    if meta['identity'] != identity(cfg):
        raise ValueError('Dataset or model changed after preparation')
    library, splits = examples(Path(cfg['dataset']))
    cache = run / meta['cache']
    paths = {i: cache / (v['sha256'] + '.npy') for i, v in library.items()}
    for path in paths.values():
        if digest(path) != meta['files'][path.name]:
            raise ValueError('Cached features changed since preparation')
    return paths, splits, fingerprint(meta)


def wait_for_gpu(run, minimum):
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if minimum <= 0 or not re.fullmatch(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', uuid):
        raise ValueError('Specify positive MiB and exactly one complete NVIDIA GPU UUID')
    ready = 0
    while ready < 2:
        try:
            result = subprocess.run(
                ['nvidia-smi', '--id=' + uuid, '--query-gpu=uuid,memory.free',
                 '--format=csv,noheader,nounits'], check=True, text=True, capture_output=True, timeout=10)
            found, free = result.stdout.strip().split(',')
            available = int(free) if found.strip() == uuid else None
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
            available = None
        ready = ready + 1 if available is not None and available >= minimum else 0
        if ready < 2:
            atomic_json(run / 'waiting.json', {'status': 'waiting_for_gpu', 'free_mib': available,
                                               'required_mib': minimum, 'updated_at': time.time()})
            time.sleep(15)
    (run / 'waiting.json').unlink(missing_ok=True)


def execute(args):
    cfg = load_config(args.config)
    run = Path(cfg['run_dir'])
    if 'focus_checkpoint' in cfg:
        cfg['focus_checkpoint'] = str((args.config.resolve().parent /
                                       Path(cfg['focus_checkpoint']).expanduser()).resolve())
    if cfg['task'] != 'audio' or cfg['model'] != 'laion/clap-htsat-unfused':
        raise ValueError('Use the CLAP SBS audio recipe')
    if (args.resume or args.wait_for_gpu is not None) and args.action != 'train':
        raise ValueError('Only train supports --resume and --wait-for-gpu')
    if args.action == 'status':
        waiting = run / 'waiting.json'
        if waiting.exists():
            return json.loads(waiting.read_text())
        status = run / 'run_state.json'
        if status.exists():
            return json.loads(status.read_text())
        return {'status': 'prepared' if (run / 'prepared.json').exists() else 'not_started'}
    run.mkdir(parents=True, exist_ok=True)
    if args.action == 'prepare-test':
        with (run / 'test-cache.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            from scripts.clap_test_data import prepare_test
            paths, rows = prepare_test(cfg, run / 'heldout', args.workers)
            return {'clips': len(paths), 'pairs': len(rows['pairs']), 'triplets': len(rows['triplets'])}
    with (run / 'clap.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'merge':
            from scripts.clap_bundle import build
            return build(cfg)
        if args.action == 'verify-merged':
            from scripts.clap_evaluation import verify_merged
            return verify_merged(cfg)
        if args.action == 'test':
            from scripts.clap_evaluation import test_bundle
            with (run / 'test-cache.lock').open('a') as cache_lock:
                fcntl.flock(cache_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return test_bundle(cfg, args.workers)
        if args.action == 'prepare':
            return prepare(cfg, args.workers)
        if args.action == 'verify':
            from scripts.clap_verify import verify
            return verify(cfg)
        if args.wait_for_gpu is not None:
            if not (run / 'prepared.json').is_file():
                raise ValueError('Prepare the dataset first')
            print('Waiting for the selected GPU before starting the training budget.', flush=True)
            wait_for_gpu(run, args.wait_for_gpu)
        else:
            (run / 'waiting.json').unlink(missing_ok=True)
        if 'focus_checkpoint' in cfg:
            from scripts.clap_focus import train_focus
            return train_focus(cfg, args.resume)
        from scripts.clap_training import train
        return train(cfg, args.resume)

"""Prepare the held-out SBS split in a separate, center-crop-only CLAP cache."""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.clap_data import FILES, SPLITS, cache_one, identity, init_worker
from scripts.coach_core.files import atomic_json, digest, read_rows


def held_out(root):
    library, hashes = {}, {}
    for item in read_rows(root / FILES[0]):
        uid, split, sha = item['id'], item['split'], item['sha256']
        if uid in library or split not in (*SPLITS, 'test'):
            raise ValueError('Duplicate item ID or invalid split')
        if not re.fullmatch('[0-9a-f]{64}', sha):
            raise ValueError('Invalid audio SHA-256')
        if hashes.setdefault(sha, split) != split:
            raise ValueError('Identical audio across splits')
        library[uid] = item

    rows, used = {'pairs': [], 'triplets': []}, set()
    for filename, kind, keys, label in (
            (FILES[1], 'pairs', ('item_id',), 'text'),
            (FILES[2], 'triplets', ('anchor', 'positive', 'negative'), 'axis')):
        for row in read_rows(root / filename):
            ids = [row[k] for k in keys]
            if (row['split'] not in (*SPLITS, 'test') or len(set(ids)) != len(ids)
                    or any(library.get(i, {}).get('split') != row['split'] for i in ids)):
                raise ValueError('Missing, duplicate or cross-split audio in ' + filename)
            if row['split'] == 'test':
                text = row[label].strip()
                if not text:
                    raise ValueError('Empty test label')
                rows[kind].append([*ids, text])
                used.update(ids)
    if not all(rows.values()):
        raise ValueError('Expected test pairs and triplets')
    return {i: library[i] for i in sorted(used)}, rows


def _check_source(root, item):
    source = (root / item['path']).resolve()
    if not source.is_relative_to(root) or not source.is_file() or digest(source) != item['sha256']:
        raise ValueError('Invalid source path or SHA-256 for ' + item['id'])


def _progress(count, total):
    if count % 250 == 0 or count == total:
        print(json.dumps({'test_checked': count, 'total': total}), flush=True)


def _reuse(cache, stamp, root, library, paths):
    manifest = cache / 'manifest.json'
    if cache.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError('Unverified test cache')
    meta = json.loads(manifest.read_text())
    if meta['identity'] != stamp or set(meta['files']) != {p.name for p in paths.values()}:
        raise ValueError('Test cache identity or file list changed')

    import numpy as np

    for count, (uid, path) in enumerate(paths.items(), 1):
        _check_source(root, library[uid])
        if path.is_symlink() or not path.is_file() or digest(path) != meta['files'][path.name]:
            raise ValueError('Test features changed since preparation')
        mel = np.load(path, allow_pickle=False, mmap_mode='r')
        if (mel.shape != (1, 1, 1001, 64) or mel.dtype != np.float16
                or not np.isfinite(mel).all()):
            raise ValueError('Invalid center-crop test features')
        _progress(count, len(paths))


def prepare_test(cfg, directory: Path, workers: int):
    if not 1 <= workers <= 32:
        raise ValueError('Choose between 1 and 32 preparation workers')
    root, run = Path(cfg['dataset']).resolve(), Path(cfg['run_dir']).resolve()
    directory = directory.resolve()
    stamp = identity(cfg)
    prepared = run / 'prepared.json'
    if prepared.exists():
        training = json.loads(prepared.read_text())
        if training['identity'] != stamp:
            raise ValueError('Dataset or base changed since training preparation')
        if directory.is_relative_to((run / training['cache']).resolve()):
            raise ValueError('Keep test data outside the training cache')
    library, rows = held_out(root)
    cache = directory / 'test-features'
    paths = {i: cache / (v['sha256'] + '.npy') for i, v in library.items()}
    print(json.dumps({'test_items': len(paths), 'rows': {k: len(v) for k, v in rows.items()}}),
          flush=True)
    if cache.exists() or cache.is_symlink():
        _reuse(cache, stamp, root, library, paths)
        return paths, rows

    # Stage into an empty private directory. cache_one trusts any existing .npy.
    # Schedule each hash once to avoid two workers writing the same temporary file.
    unique = {}
    for item in library.values():
        if item['sha256'] in unique:
            _check_source(root, item)
        else:
            unique[item['sha256']] = item
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        jobs = ((root, stage, item) for item in unique.values())
        files = {}
        with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(cfg['model_dir'],)) as pool:
            for count, (name, sha) in enumerate(pool.map(cache_one, jobs, chunksize=8), 1):
                files[name] = sha
                _progress(count, len(unique))
        atomic_json(stage / 'manifest.json', {'identity': stamp, 'files': files})
        stage.rename(cache)
    return paths, rows

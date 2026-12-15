"""Offline MuQ-MuLan embeddings for the SBS free-caption adaptation split."""

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.coach_core.files import digest, read_rows

MODEL = 'OpenMuQ/MuQ-MuLan-large'
REVISION = '2e01c796b71dca71b45251384c04cd7b237c9020'
PROTOCOL = 'sbs-caption-v1'
SPLITS = ('train', 'validation', 'test')
CAPTION = 'validated_human_caption'
# oboro-ai/SBS-Music-Training at faa55a18bb9a6e6ec786325f43500bb2758563cc.
MANIFESTS = {
    'items.jsonl': 'daba184c00e1de45c42add09a140a85151842775f8fb79aef1901e706d7a7819',
    'text_pairs.jsonl': 'eb0f0242139eaad7c9fe66ff83bebce8dae8519af046a60e45032c16d1ea56b8',
    'caption_adaptation/text_pairs.jsonl': '29f6cdb622dc8ae84dc4e8ab90bfd072419fa9505d5db099789cfcb752b4b9a0',
}
# The two towers use the same pinned revisions as Oboro Loom v0.7.2.
WEIGHTS = {
    'mulan': {
        'config.json': '8fefc545ef87ecd9bcde7417dd03464370c48c321f36dcff20266a752079e468',
        'pytorch_model.bin': 'd42ae3f7cb9b66759ee0089ddc70e2f28b130c2d8ba621457358272d32dd0444',
    },
    'audio': {  # OpenMuQ/MuQ-large-msd-iter at 0562a57814f6f8bbd9fdea0a25921a2fce1a841a
        'config.json': '237335ee27d8fb951ce778701a12a79e06c51ae636dd786f97e45f51ce532543',
        'model.safetensors': '273febab2be02872c37d2c37e48a9d6c52c1c9392f3eeeabd498efa281ccb7a6',
    },
    'text': {  # FacebookAI/xlm-roberta-base at e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
        'config.json': 'd66ed8cd4f2a93b358c245e50736fa389ed4f35c0bae7aad0b32abb20c62b579',
        'model.safetensors': '6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb',
        'tokenizer.json': 'a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c',
        'tokenizer_config.json': '994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce',
        'sentencepiece.bpe.model': 'cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865',
    },
}


def _rows(root, filename):
    file = root / 'profiles' / filename
    if digest(file) != MANIFESTS[filename]:
        raise ValueError(f'Unexpected SBS manifest SHA-256 for {filename}')
    return read_rows(file)


def _examples(root, split, train_limit):
    if split not in SPLITS or train_limit < 0 or (train_limit and split != 'train'):
        raise ValueError('Invalid split or training limit')
    items = {r['id']: r for r in _rows(root, 'items.jsonl')}
    tags, captions, owners = [], [], {}

    def claim(field, key, part):
        if part not in SPLITS or owners.setdefault((field, key), part) != part:
            raise ValueError(f'Conflicting {field} split for {key}')

    for row in _rows(root, 'text_pairs.jsonl'):
        uid, part = row['item_id'], row['split']
        if items[uid]['split'] != part:
            raise ValueError('Main SBS pair and source split differ')
        # All 506 original descriptions are repartitioned below, including their audio.
        if row['kind'] == CAPTION:
            continue
        claim('audio', items[uid]['sha256'], part)
        if part == split:
            tags.append((row['text'], uid))

    for row in _rows(root, 'caption_adaptation/text_pairs.jsonl'):
        uid, part = row['item_id'], row['split']
        if (row['kind'] != CAPTION or row['parent_split'] != 'test'
                or items[uid]['split'] != 'test' or not row['text'].strip()):
            raise ValueError('Invalid SBS caption source')
        claim('audio', items[uid]['sha256'], part)
        for field in ('artist_component', 'text_group'):
            claim(field, row[field], part)
        if part == split:
            captions.append((row['text'], uid))

    tag_ids = {uid for _, uid in tags}
    if train_limit:
        # Sampling by digest avoids concentrating a short run on the first source.
        tag_ids = set(sorted(tag_ids, key=lambda uid: items[uid]['sha256'])[:train_limit])
        tags = [(text, uid) for text, uid in tags if uid in tag_ids]
    gallery = sorted(tag_ids | {uid for _, uid in captions})
    if not gallery or not captions:
        raise ValueError('Empty SBS gallery or caption split')
    return [items[uid] for uid in gallery], captions, tags


def _local_model(root, temporary, device):
    import torch
    from muq import MuQMuLan

    # MuQ 0.1.0 selects each architecture by a substring of its path. Expose
    # only verified files, including for its lazily initialized XLM-R tokenizer.
    aliases = {'mulan': 'mulan', 'audio': 'MuQ-large-msd-iter', 'text': 'xlm-roberta-base'}
    for part, alias in aliases.items():
        src = root / alias if (root / alias).is_dir() else root / part
        dest = temporary / alias
        dest.mkdir()
        for name, sha in WEIGHTS[part].items():
            path = src / name
            if part == 'text' and name not in ('model.safetensors', 'config.json') and not path.exists():
                continue
            if digest(path) != sha:
                raise ValueError(f'Unexpected model SHA-256 for {part}/{name}')
            (dest / name).symlink_to(path.resolve())
    if not any((temporary / aliases['text'] / name).is_file()
               for name in ('tokenizer.json', 'sentencepiece.bpe.model')):
        raise ValueError('Missing local XLM-R tokenizer')
    base = temporary / 'mulan'
    config = json.loads((base / 'config.json').read_text())
    for tower in ('audio', 'text'):
        config[tower + '_model']['name'] = str(temporary / aliases[tower])
    model = MuQMuLan(config=config, hf_hub_cache_dir=str(temporary))
    state = torch.load(base / 'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().to(device=device, dtype=torch.float32)


def _waveform(root, item):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    path = (root / item['path']).resolve()
    if not path.is_relative_to(root) or not path.is_file() or digest(path) != item['sha256']:
        raise ValueError('Invalid path or audio SHA-256 for ' + item['id'])
    samples, rate = sf.read(path, dtype='float32', always_2d=True)
    wave = samples.mean(axis=1)
    if rate != 24000:
        divisor = math.gcd(rate, 24000)
        wave = resample_poly(wave, 24000 // divisor, rate // divisor)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError('Invalid waveform for ' + item['id'])
    size = 240000
    if wave.size < size:
        wave = np.tile(wave, math.ceil(size / wave.size))
        return wave[:size]
    start = (wave.size - size) // 2
    return wave[start:start + size]


def _normalized(raw, n):
    import numpy as np

    vectors = raw.float().cpu().numpy()
    if vectors.shape != (n, 512):
        raise ValueError('Unexpected MuQ embedding shape')
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms < 1e-12).any():
        raise ValueError('Invalid MuQ vectors')
    return vectors / norms


def _progress(stage, done, total):
    print(f'MuQ {stage} {done}/{total}', file=sys.stderr, flush=True)


def _encode_text(model, texts, batch_size):
    import numpy as np

    # The MuQ pooling layer averages padding too. Equal token lengths preserve
    # single-query semantics while allowing batches for repeated tag patterns.
    lengths = model.mulan_module.text.tokenizer(texts, padding=False, truncation=False)['input_ids']
    groups = {}
    for i, tokens in enumerate(lengths):
        if not 0 < len(tokens) <= 512:
            raise ValueError('Unexpected XLM-R token count')
        groups.setdefault(len(tokens), []).append(i)
    output = np.empty((len(texts), 512), dtype=np.float32)
    done = 0
    for indices in groups.values():
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start + batch_size]
            output[ids] = _normalized(model(texts=[texts[i] for i in ids]), len(ids))
            done += len(ids)
            if done % 256 < len(ids) or done == len(texts):
                _progress('text', done, len(texts))
    return output


def _encode_audio(model, root, items, device, batch_size):
    import numpy as np
    import torch

    output = np.empty((len(items), 512), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=min(4, batch_size)) as pool:
        def submit(start):
            return [pool.submit(_waveform, root, row) for row in items[start:start + batch_size]]

        pending = submit(0)
        for start in range(0, len(items), batch_size):
            batch = np.stack([future.result() for future in pending])
            pending = submit(start + batch_size)
            # All inputs already contain one ten-second window. MuQMuLan.forward
            # otherwise re-slices and encodes each recording serially.
            wave = torch.from_numpy(batch).to(device)
            raw = model.mulan_module.get_audio_latents(wave)
            end = start + len(batch)
            output[start:end] = _normalized(raw, len(batch))
            if start == 0 or end % 128 < len(batch) or end == len(items):
                _progress('audio', end, len(items))
    return output


def prepare(dataset: Path, model_dir: Path, output: Path, split: str, device: str,
            batch_size: int, train_limit: int = 0) -> None:
    if batch_size < 1:
        raise ValueError('Batch size must be positive')
    root = dataset.resolve()
    items, captions, tags = _examples(root, split, train_limit)
    import numpy as np
    import torch

    audio_ids = [item['id'] for item in items]
    texts, targets = map(list, zip(*captions))
    arrays = dict(audio_ids=np.asarray(audio_ids), target_ids=np.asarray(targets),
                  split=split, model=MODEL, revision=REVISION, protocol=PROTOCOL)
    print(f'MuQ {split}: {len(items)} tracks, {len(texts)} captions. Loading local model.',
          file=sys.stderr, flush=True)
    with TemporaryDirectory() as temporary, torch.inference_mode():
        model = _local_model(model_dir, Path(temporary), device)
        arrays['text'] = _encode_text(model, texts, batch_size)
        if split == 'train':
            queries = sorted({text for text, _ in tags})
            qids = {text: i for i, text in enumerate(queries)}
            aids = {uid: i for i, uid in enumerate(audio_ids)}
            edges = sorted({(qids[text], aids[uid]) for text, uid in tags})
            arrays['auxiliary_indices'] = np.asarray(edges, dtype=np.int64).T
            arrays['auxiliary_text'] = _encode_text(model, queries, batch_size)
        arrays['audio'] = _encode_audio(model, root, items, device, batch_size)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        path = Path(temp) / (split + '.npz')
        np.savez(path, **arrays)
        path.replace(output / path.name)

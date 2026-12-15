"""Fold an SBS text adapter into the pinned MuQ-MuLan output projection."""

import hashlib
import io
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from scripts.coach_core.files import atomic_json, digest
from scripts.muq_prepare import MODEL, PROTOCOL, REVISION, WEIGHTS

IDENTITY = dict(model=MODEL, revision=REVISION, protocol=PROTOCOL, kind='muq-text-residual-v1')
# MuQ 0.1.0 exposes mulan_module as a property. The state dict uses mulan.
WEIGHT = 'mulan.text_to_latents.weight'
BIAS = 'mulan.text_to_latents.bias'


def _read_adapter(path):
    import numpy as np
    import torch

    raw = path.read_bytes()
    keys = (*IDENTITY, 'step', 'train_sha256', 'validation_sha256', 'down', 'up')
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError('Duplicate adapter fields')
            data = {key: archive[key] for key in keys}
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError) as error:
        raise ValueError('Invalid MuQ adapter archive') from error
    for key, expected in IDENTITY.items():
        field = data[key]
        if field.shape != () or field.dtype.kind != 'U' or field.item() != expected:
            raise ValueError('Unexpected MuQ adapter ' + key)
    step = data['step']
    if step.shape != () or step.dtype.kind not in 'iu' or step.item() < 0:
        raise ValueError('Invalid adapter step')
    info = dict(IDENTITY, step=step.item(), adapter_sha256=hashlib.sha256(raw).hexdigest())
    for key in ('train_sha256', 'validation_sha256'):
        field = data[key]
        if field.shape != () or field.dtype.kind != 'U' or not re.fullmatch('[a-f0-9]{64}', field.item()):
            raise ValueError('Invalid adapter ' + key)
        info[key] = field.item()
    if info['train_sha256'] == info['validation_sha256']:
        raise ValueError('Training and validation banks must differ')
    down, up = data['down'], data['up']
    if (down.ndim != 2 or down.shape[0] != 512 or down.shape[1] == 0
            or up.shape != (down.shape[1], 512)
            or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (down, up))):
        raise ValueError('Invalid MuQ adapter matrices')
    info['rank'] = down.shape[1]
    return torch.from_numpy(down), torch.from_numpy(up), info


def _fold(state, down, up):
    import torch
    from torch.nn.functional import linear, normalize

    weight, bias = state.get(WEIGHT), state.get(BIAS)
    for value, shape in ((weight, (512, 768)), (bias, (512,))):
        if (not isinstance(value, torch.Tensor) or value.shape != shape
                or value.dtype != torch.float32 or not torch.isfinite(value).all()):
            raise ValueError('Incompatible MuQ text projection')
    # L2 normalization removes the initial scale. For a row vector x, folding
    # x + x @ down @ up into a Linear layer transforms both weight and bias.
    state[WEIGHT] = weight + up.T @ (down.T @ weight)
    state[BIAS] = bias + (bias @ down) @ up
    if not all(torch.isfinite(state[key]).all() for key in (WEIGHT, BIAS)):
        raise ValueError('Nonfinite merged MuQ text projection')
    probe = torch.randn(8, 768, generator=torch.Generator().manual_seed(7))
    text = normalize(linear(probe, weight, bias))
    expected = normalize(text + (text @ down) @ up)
    actual = normalize(linear(probe, state[WEIGHT], state[BIAS]))
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
    return (actual - expected).abs().max().item()


def merge(model_dir: Path, adapter: Path, output: Path) -> dict:
    """Write a fresh local MuQ checkpoint. Its two upstream towers stay external."""
    import torch

    if os.path.lexists(output):
        raise FileExistsError('MuQ merge requires a new output directory')
    down, up, info = _read_adapter(adapter)
    base = model_dir / 'mulan'
    for name, sha in WEIGHTS['mulan'].items():
        if digest(base / name) != sha:
            raise ValueError('Unexpected MuQ base SHA-256 for ' + name)
    info['base_sha256'] = WEIGHTS['mulan']['pytorch_model.bin']
    state = torch.load(base / 'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
    info['probe_max_abs_error'] = _fold(state, down, up)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        shutil.copyfile(base / 'config.json', root / 'config.json')
        torch.save(state, root / 'pytorch_model.bin')
        info['files'] = {name: digest(root / name) for name in WEIGHTS['mulan']}
        if info['files']['config.json'] != WEIGHTS['mulan']['config.json']:
            raise ValueError('MuQ configuration changed during export')
        atomic_json(root / 'merge.json', info)
        if os.path.lexists(output):
            raise FileExistsError('MuQ merge output appeared during export')
        root.rename(output)
    return info

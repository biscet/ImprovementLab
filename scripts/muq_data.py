"""Read the two development banks. Held-out scoring lives in OboroLabs."""

import hashlib
import io
from dataclasses import dataclass

import numpy as np
import torch

from scripts.muq_prepare import MODEL, PROTOCOL, REVISION

IDENTITY = dict(model=MODEL, revision=REVISION, protocol=PROTOCOL)
KIND = 'muq-text-residual-v1'


@dataclass
class Bank:
    audio: torch.Tensor
    text: torch.Tensor
    targets: torch.Tensor
    ids: set
    sha256: str
    auxiliary: torch.Tensor | None = None
    edges: torch.Tensor | None = None


def _read(path, split, device):
    def vectors(key):
        matrix = z[key]
        if (matrix.dtype != np.float32 or matrix.ndim != 2 or not len(matrix)
                or matrix.shape[1] != 512):
            raise ValueError(f'Invalid {key} shape or dtype')
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms < 1e-12).any():
            raise ValueError(f'Degenerate {key} embedding')
        return torch.from_numpy(matrix / norms).to(device)

    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if len(set(z.files)) != len(z.files):
            raise ValueError('Duplicate NPZ members')
        for key, value in dict(IDENTITY, split=split).items():
            if z[key].shape != () or z[key].item() != value:
                raise ValueError(f'Unexpected MuQ {key}')
        audio, text = vectors('audio'), vectors('text')
        ids, targets = z['audio_ids'], z['target_ids']
        for values, size in ((ids, len(audio)), (targets, len(text))):
            if (values.shape != (size,) or values.dtype.kind != 'U'
                    or any(not item.strip() for item in values)):
                raise ValueError('Invalid MuQ identifiers')
        lookup = {name: i for i, name in enumerate(ids)}
        if len(lookup) != len(ids) or set(targets) - set(lookup):
            raise ValueError('Duplicate audio or missing caption target')
        y = torch.tensor([lookup[name] for name in targets], device=device)
        bank = Bank(audio, text, y, set(lookup), hashlib.sha256(raw).hexdigest())
        if split == 'train':
            bank.auxiliary = vectors('auxiliary_text')
            edges = z['auxiliary_indices']
            if (edges.ndim != 2 or edges.shape[0] != 2 or not edges.shape[1]
                    or edges.dtype != np.int64 or edges.min() < 0
                    or edges[1].max() >= len(audio)
                    or set(edges[0]) != set(range(len(bank.auxiliary)))):
                raise ValueError('Invalid MuQ tag associations')
            bank.edges = torch.from_numpy(edges).to(device)
    return bank


def read_banks(root, device):
    train = _read(root / 'train.npz', 'train', device)
    val = _read(root / 'validation.npz', 'validation', device)
    if train.ids & val.ids:
        raise ValueError('Train and validation share audio IDs')
    return train, val

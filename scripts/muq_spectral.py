"""Fit a one-step MuQ text adapter with ridge regression and a spectral correction."""

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import torch

from scripts.coach_core.files import atomic_json, digest
from scripts.muq_data import read_banks
from scripts.muq_train import _exclusive, _export, evaluate

PRESETS = {'ridge16': (10., 16), 'ridge4': (5., 4)}


# Check the factors and scores directly instead of relying on BLAS flags.
@np.errstate(over='ignore', invalid='ignore', divide='ignore')
def fit(x, a, y, lam, rank):
    """Fit on unit rows of text, the training gallery and each text's matched audio."""
    x, a, y = (np.asarray(z, dtype=np.float64) for z in (x, a, y))
    if (x.ndim != 2 or a.ndim != 2 or not x.size or not a.size or x.shape != y.shape
            or a.shape[1] != x.shape[1] or not all(np.isfinite(z).all() for z in (x, a, y))):
        raise ValueError('Expected finite MuQ training matrices and paired captions')
    if not np.isfinite(lam) or lam <= 0 or type(rank) is not int or not 1 <= rank <= x.shape[1]:
        raise ValueError('Invalid ridge penalty or rank')

    # Regress onto each positive minus the softmax-weighted gallery average.
    logits = 10 * x @ a.T
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    residual = y - weights @ a
    left = x.T
    right = 2 * np.linalg.solve(x @ x.T + lam * np.eye(len(x)), residual)

    # Truncate the product via compact QR without forming a full projection.
    p, b = np.linalg.qr(left)
    q, c = np.linalg.qr(right.T)
    u, d, v = np.linalg.svd(b @ c.T, full_matrices=False)
    down = (p @ u[:, :rank]) * np.sqrt(d[:rank])
    up = np.sqrt(d[:rank])[:, None] * (v[:rank] @ q.T)
    if down.shape[1] < rank:
        # Keep small fixture banks compatible with the requested adapter width.
        pad = rank - down.shape[1]
        down = np.pad(down, ((0, 0), (0, pad)))
        up = np.pad(up, ((0, pad), (0, 0)))

    # Compose the ridge update with 25% attenuation along the leading
    # component of the centered audio-text gap. A constant gap has no such axis.
    gap = y - x
    _, singular, vt = np.linalg.svd(gap - gap.mean(0), full_matrices=False)
    pc = vt[:1] if singular[0] > 1e-12 else np.zeros_like(vt[:1])
    down = np.column_stack([down, pc.T + down @ (up @ pc.T)])
    up = np.vstack([up, -.25 * pc])
    stats = {
        'ridge_energy': float(np.sum(d[:rank] ** 2) / np.sum(d ** 2)) if d[0] > 0 else 0.,
        'mismatch_pc1': float(singular[0] ** 2 / np.sum(singular ** 2)) if singular[0] > 1e-12 else 0.,
    }
    return down, up, stats


def _training_arrays(path, bank):
    # Reuse the validated target indices and normalize the original rows in
    # float64 to avoid rounding the inputs before the two decompositions.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != bank.sha256:
        raise ValueError('MuQ training bank changed after validation')
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        def unit(key):
            rows = archive[key].astype(np.float64)
            return rows / np.linalg.norm(rows, axis=1, keepdims=True)

        x, a = unit('text'), unit('audio')
    return x, a, a[bank.targets.numpy()]


def train(args):
    """Fit one fixed CPU preset and report validation on both candidate pools."""
    if args.preset not in PRESETS:
        raise ValueError('Unknown MuQ spectral preset')
    lam, rank = PRESETS[args.preset]
    with _exclusive(args.run_dir, resume=False):
        training, validation = read_banks(args.banks, 'cpu')
        arrays = _training_arrays(args.banks / 'train.npz', training)
        down, up, stats = fit(*arrays, lam, rank)
        params = tuple(torch.from_numpy(z.astype(np.float32)) for z in (down, up))
        identity = (params[0], torch.zeros_like(params[1]))
        subset, targets = torch.unique(validation.targets, sorted=True, return_inverse=True)
        captioned = SimpleNamespace(text=validation.text, audio=validation.audio[subset], targets=targets)
        provenance = dict(train_sha256=training.sha256, validation_sha256=validation.sha256)
        report = dict(status='complete', preset=args.preset, step=1, rank=rank + 1,
                      ridge_lambda=lam, truncated_rank=rank, **stats, **provenance,
                      baseline=evaluate(validation, identity), validation=evaluate(validation, params),
                      baseline_captioned=evaluate(captioned, identity), validation_captioned=evaluate(captioned, params))
        output = args.run_dir / 'best.npz'
        _export(output, params, 1, provenance)
        report['adapter_sha256'] = digest(output)
        atomic_json(args.run_dir / 'status.json', report)
        return report

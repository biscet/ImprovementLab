"""Fit an additive MuQ text correction on train tags while penalizing caption drift."""

from types import SimpleNamespace

import numpy as np
import torch

from scripts.coach_core.files import atomic_json
from scripts.muq_data import read_banks
from scripts.muq_merge import _read_adapter
from scripts.muq_train import _exclusive, _export, evaluate, project


# Check the factors and scores directly instead of relying on BLAS flags.
@np.errstate(over='ignore', invalid='ignore', divide='ignore')
def fit(captions, tags, audio, edges, parent):
    """Return the parent factors concatenated with a rank-12 tag correction."""
    x, t, a = (np.asarray(z, dtype=np.float64) for z in (captions, tags, audio))
    left, right = (np.asarray(z, dtype=np.float64) for z in parent)
    # A tag may have multiple positives. Every distinct match gets equal weight.
    tagged = a[np.unique(edges[1])]
    targets = np.zeros((len(t), len(a)))
    targets[edges[0], edges[1]] = 1
    counts = targets.sum(axis=1, keepdims=True)
    if (counts == 0).any():
        raise ValueError('Every MuQ training tag needs a positive recording')
    targets /= counts
    y = targets @ a

    # Compare against the parent on the same set of tagged recordings.
    anchored = t + (t @ left) @ right
    anchored /= np.linalg.norm(anchored, axis=1, keepdims=True).clip(min=1e-12)
    logits = 40 * anchored @ tagged.T
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected = (weights / weights.sum(axis=1, keepdims=True)) @ tagged
    residual = y - expected

    # Ridge with a separate penalty for moving the training caption vectors.
    gram = t.T @ t + 5 * len(t) / len(x) * (x.T @ x)
    kernel = np.linalg.solve(gram + 3 * np.eye(x.shape[1]), t.T)
    p, b = np.linalg.qr(kernel)
    q, c = np.linalg.qr(residual.T)
    u, d, vt = np.linalg.svd(b @ c.T, full_matrices=False)
    scale = np.sqrt(d[:12])
    down = (p @ u[:, :12]) * scale
    up = scale[:, None] * (vt[:12] @ q.T)
    # Preserve the parent exactly and apply one quarter of the fitted update.
    return (np.column_stack([left, down]).astype(np.float32),
            np.vstack([right, .25 * up]).astype(np.float32))


def _tag_metrics(bank, params):
    """Report in-sample rankings of the first matching recording for each tag."""
    scores = project(bank.auxiliary, params) @ bank.audio.T
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite MuQ tag scores')
    order = scores.argsort(dim=1, descending=True, stable=True)
    tag, track = bank.edges
    rank = 1 + (order[tag] == track[:, None]).int().argmax(1)
    first = torch.full((len(bank.auxiliary),), len(bank.audio) + 1, dtype=torch.int64)
    first.scatter_reduce_(0, tag, rank, reduce='amin')
    return dict(queries=len(first), gallery=len(bank.audio), hits_at_1=int((first <= 1).sum()),
                hits_at_5=int((first <= 5).sum()), mrr=float(first.double().reciprocal().mean()))


def train(args):
    """Fit on the training bank once, then evaluate the fixed export on validation."""
    with _exclusive(args.run_dir, resume=False):
        training, validation = read_banks(args.banks, 'cpu')
        down, up, info = _read_adapter(args.from_adapter)
        provenance = dict(train_sha256=training.sha256, validation_sha256=validation.sha256)
        if any(info[k] != v for k, v in provenance.items()):
            raise ValueError('MuQ parent adapter does not match the two development banks')
        if np.intersect1d(training.targets.numpy(), training.edges[1].numpy()).size:
            raise ValueError('Tagged recordings overlap MuQ caption targets')
        parent = (down, up)
        fitted = fit(training.text.numpy(), training.auxiliary.numpy(), training.audio.numpy(),
                     training.edges.numpy(), (down.numpy(), up.numpy()))
        output = args.run_dir / 'best.npz'
        _export(output, tuple(torch.from_numpy(z) for z in fitted), info['step'] + 1, provenance)
        low, high, meta = _read_adapter(output)
        params = (low, high)
        subset, index = torch.unique(validation.targets, sorted=True, return_inverse=True)
        own = SimpleNamespace(audio=validation.audio[subset], text=validation.text, targets=index)
        report = dict(status='complete', parent_sha256=info['adapter_sha256'], **meta,
                      baseline=evaluate(validation, parent), validation=evaluate(validation, params),
                      baseline_captioned=evaluate(own, parent), validation_captioned=evaluate(own, params),
                      baseline_train_tags=_tag_metrics(training, parent), train_tags=_tag_metrics(training, params))
        atomic_json(args.run_dir / 'status.json', report)
        return report

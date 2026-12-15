"""One-step MuQ alignment using train-only caption pairs and tagged audio."""

from types import SimpleNamespace

import numpy as np
import torch

from scripts.coach_core.files import atomic_json, digest
from scripts.muq_data import read_banks
from scripts.muq_train import _exclusive, _export, evaluate

PRESETS = ('broad', 'narrow8')


def _gate(x, tags, mean):
    # Fit a near-constant response for captions and penalize movement of tags.
    gram = x.T @ x + (len(x) / len(tags)) * 10. * (tags.T @ tags)
    direction = np.linalg.solve(gram + np.eye(x.shape[1]) * .1, mean)
    response = mean @ direction
    if response <= 1e-12:
        raise ValueError('Caption mean cannot define an alignment direction')
    return direction / response


def _residual(x, paired, gate):
    # Ridge regression on centered pairs. The QR factors keep the SVD small.
    mean = x.mean(0)
    centered = x - mean
    left = centered.T - np.outer(gate, centered @ mean)
    right = np.linalg.solve(centered @ centered.T + np.eye(len(x)) * 3.,
                            paired - paired.mean(0))
    p, b = np.linalg.qr(left, mode='reduced')
    q, c = np.linalg.qr(right.T, mode='reduced')
    u, d, vt = np.linalg.svd(b @ c.T, full_matrices=False)
    scale = (.1 * d[:7]) ** .5
    down = p @ (u[:, :7] * scale)
    up = (scale[:, None] * vt[:7]) @ q.T
    if len(scale) < 7:
        # Keep the exported shape stable on small synthetic banks.
        down = np.pad(down, ((0, 0), (0, 7 - len(scale))))
        up = np.pad(up, ((0, 7 - len(scale)), (0, 0)))
    return down, up


# Accelerate can raise floating-point flags for finite matrix products.
# Check the actual factors and retrieval scores before exporting.
@np.errstate(over='ignore', invalid='ignore', divide='ignore')
def fit(X, B, T, A):
    """Return both presets from unit rows of text X, paired audio B, tags T and auxiliary audio A."""
    x, paired, tags, audio = matrices = tuple(np.asarray(z, dtype=np.float64) for z in (X, B, T, A))
    if (any(z.ndim != 2 or not z.size or not np.isfinite(z).all() for z in matrices)
            or x.shape != paired.shape or tags.shape[1] != x.shape[1] or audio.shape[1] != x.shape[1]):
        raise ValueError('Expected finite aligned MuQ matrices and one audio match per caption')

    mean = x.mean(0)
    gate = _gate(x, tags, mean)
    gains = x @ gate
    queries = x - np.outer(gains, mean)
    order = np.argsort(-(queries @ audio.T), axis=1, kind='stable')

    def margin(top, penalty):
        # Seek a 0.4 score margin over the mean of the top tagged distractors.
        pairs = paired - audio[order[:, :top]].mean(1)
        design = gains[:, None] * pairs
        errors = .4 - (queries * pairs).sum(1)
        return design.T @ np.linalg.solve(design @ design.T + np.eye(len(x)) * penalty, errors)

    near = margin(5, 10.)
    far = margin(100, 2.)
    ma, mb = audio.mean(0), paired.mean(0)
    within_a = (audio - ma).T @ (audio - ma)
    within_b = (paired - mb).T @ (paired - mb) * len(audio) / len(paired)
    cov = (within_a + within_b) / 2
    align = np.linalg.solve(cov + np.eye(x.shape[1]) * 5., mb - ma)
    size = np.linalg.norm(align)
    if size > 0:
        align *= np.linalg.norm(mb - ma) / size
    blend = (near + far + 1.5 * align) / 3 - mean
    down, up = _residual(x, paired, gate)
    return {
        'broad': (gate[:, None], blend[None, :]),
        'narrow8': (np.column_stack((gate, down)), np.vstack((near - mean, up))),
    }


def train(args):
    """Fit the selected preset on CPU and report both validation galleries."""
    if args.preset not in PRESETS:
        raise ValueError('Unknown MuQ alignment preset')
    with _exclusive(args.run_dir, resume=False):
        training, validation = read_banks(args.banks, 'cpu')
        targets = training.targets.numpy()
        auxiliary = np.unique(training.edges[1].numpy())
        if np.intersect1d(targets, auxiliary).size:
            raise ValueError('Tagged distractors overlap caption targets')
        audio = training.audio.numpy()
        fitted = fit(training.text.numpy(), audio[targets], training.auxiliary.numpy(), audio[auxiliary])
        params = tuple(torch.as_tensor(z, dtype=torch.float32).contiguous() for z in fitted[args.preset])
        identity = (params[0], torch.zeros_like(params[1]))
        subset, indices = torch.unique(validation.targets, sorted=True, return_inverse=True)
        captioned = SimpleNamespace(text=validation.text, audio=validation.audio[subset], targets=indices)
        provenance = dict(train_sha256=training.sha256, validation_sha256=validation.sha256)
        report = dict(status='complete', preset=args.preset, step=1, rank=params[0].shape[1],
                      training_queries=len(targets), tagged_recordings=len(auxiliary), **provenance,
                      baseline=evaluate(validation, identity), validation=evaluate(validation, params),
                      baseline_captioned=evaluate(captioned, identity), validation_captioned=evaluate(captioned, params))
        output = args.run_dir / 'best.npz'
        _export(output, params, 1, provenance)
        report['adapter_sha256'] = digest(output)
        atomic_json(args.run_dir / 'status.json', report)
        return report

"""Interpolate two compatible text residuals before L2 normalization."""

import torch
from scripts.coach_core.files import atomic_json, digest
from scripts.muq_data import read_banks
from scripts.muq_merge import _read_adapter
from scripts.muq_train import _exclusive, _export, evaluate


def blend(args):
    """Use a convex combination of the two residual maps with no refactorization."""
    if not 0 < args.share < 1:
        raise ValueError('Second adapter share must be strictly between zero and one')
    with _exclusive(args.run_dir, resume=False):
        train, val = read_banks(args.banks, 'cpu')
        provenance = dict(train_sha256=train.sha256, validation_sha256=val.sha256)
        left, right = _read_adapter(args.first), _read_adapter(args.second)
        for _, _, info in (left, right):
            if any(info[k] != expected for k, expected in provenance.items()):
                raise ValueError('MuQ adapters must match the two development banks')
        down = torch.cat((left[0], right[0]), dim=1)
        up = torch.cat(((1 - args.share) * left[1], args.share * right[1]), dim=0)
        validation = evaluate(val, (down, up))
        path = args.run_dir / 'best.npz'
        # Preserve the primary checkpoint step for provenance.
        step = left[2]['step']
        _export(path, (down, up), step, provenance)
        report = dict(status='complete', step=step, rank=down.shape[1], share=args.share,
                      first_sha256=left[2]['adapter_sha256'], second_sha256=right[2]['adapter_sha256'],
                      adapter_sha256=digest(path), validation=validation, **provenance)
        atomic_json(args.run_dir / 'status.json', report)
        return report

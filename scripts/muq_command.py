"""Offline MuQ caption adaptation commands. Keep help and status dependency-free."""

import json
from pathlib import Path


def add_parser(commands):
    muq = commands.add_parser('muq', help='adapt the MuQ-MuLan text projection on SBS captions')
    actions = muq.add_subparsers(dest='action', required=True)
    prepare = actions.add_parser('prepare', help='encode one split with local frozen weights')
    prepare.add_argument('--dataset', type=Path, required=True)
    prepare.add_argument('--model-dir', type=Path, required=True)
    prepare.add_argument('--split', choices=('train', 'validation', 'test'), required=True)
    prepare.add_argument('--train-limit', type=int, default=0,
                         help='max additional tagged recordings for training (0 uses all)')
    prepare.add_argument('--batch-size', type=int, default=8)
    prepare.add_argument('--device', choices=('cpu', 'cuda', 'mps'), default='cpu')
    train = actions.add_parser('train', help='fit a residual text projection and select on validation')
    train.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    train.add_argument('--seconds', type=int, default=3600, help='total training budget including prior segments')
    train.add_argument('--rank', type=int, default=8)
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--learning-rate', type=float, default=0.0001)
    train.add_argument('--accumulation', type=int, default=1, help='independent mini-batches per optimizer step')
    train.add_argument('--eval-seconds', type=int, default=180)
    train.add_argument('--save-seconds', type=int, default=60)
    train.add_argument('--resume', action='store_true', help='resume an interrupted run with identical settings')
    tags = actions.add_parser('refine-tags', help='fit a tag correction on a frozen MuQ caption adapter')
    tags.add_argument('--from-adapter', type=Path, required=True)
    blend = actions.add_parser('blend', help='interpolate the residual maps of two compatible adapters')
    blend.add_argument('--first', type=Path, required=True)
    blend.add_argument('--second', type=Path, required=True)
    blend.add_argument('--share', type=float, required=True, help='fraction of the second residual, between 0 and 1')
    calibrate = actions.add_parser('calibrate', help='fit a fixed CPU preset on cached MuQ training pairs')
    calibrate.add_argument('--preset', required=True, choices=('ridge16', 'ridge4', 'broad', 'narrow8'))
    cycles = actions.add_parser('cycles', help='run ten strategies starting from the best validated adapter')
    cycles.add_argument('--from-adapter', type=Path, required=True)
    cycles.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    cycles.add_argument('--seconds', type=int, default=120, help='training seconds per cycle')
    cycles.add_argument('--seed', type=int, default=42)
    cycles.add_argument('--resume', action='store_true')
    status = actions.add_parser('status', help='read aggregate progress')
    for command in (prepare, train, cycles, calibrate, blend, tags):
        command.add_argument('--banks', type=Path, required=True)
    for command in (train, status, cycles, calibrate, blend, tags):
        command.add_argument('--run-dir', type=Path, required=True)
    merge = actions.add_parser('merge', help='fold an exported adapter into a copy of the text projection')
    for name in ('model-dir', 'adapter', 'output'):
        merge.add_argument('--' + name, type=Path, required=True)


def execute(args):
    if args.action == 'refine-tags':
        from scripts.muq_tagcontrast import train
        return train(args)
    if args.action == 'blend':
        from scripts.muq_blend import blend
        return blend(args)
    if args.action == 'calibrate':
        if args.preset in ('broad', 'narrow8'):
            from scripts.muq_alignment import train
        else:
            from scripts.muq_spectral import train
        return train(args)
    if args.action == 'cycles':
        from scripts.muq_cycles import cycles
        return cycles(args)
    if args.action == 'status':
        return json.loads((args.run_dir / 'status.json').read_text())
    if args.action == 'prepare':
        from scripts.muq_prepare import prepare
        from scripts.coach_core.files import digest
        path = args.banks / (args.split + '.npz')
        if path.exists():
            raise FileExistsError('Choose a new bank directory or a missing split')
        prepare(args.dataset, args.model_dir, args.banks, args.split, args.device,
                args.batch_size, args.train_limit)
        return {'split': args.split, 'sha256': digest(path)}
    if args.action == 'merge':
        from scripts.muq_merge import merge
        return merge(args.model_dir, args.adapter, args.output)
    from scripts.muq_train import train
    return train(args)

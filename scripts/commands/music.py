"""Train SBS retrieval models, adapt MuQ, or export and verify Aria Lite."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    train = subparsers.add_parser('train', help='fit one profile and similarity axis')
    train.add_argument('--dataset', type=Path, required=True, help='SBS-Music-Training data directory')
    train.add_argument('--profile', required=True, choices=('mert', 'mert-mixed', 'clap', 'music-clap', 'muq', 'hybrid', 'custom'))
    train.add_argument('--axis', required=True, help='SBS comparison axis, e.g. genre or melody')
    train.add_argument('--publisher', help='public credit to include in this trained head')
    train.add_argument('--output', type=Path, required=True, help='new head JSON, e.g. runs/genre.json')
    clap = subparsers.add_parser('clap', help='fine-tune CLAP on SBS captions and triplets')
    clap.add_argument('action', choices=('prepare', 'verify', 'train', 'status', 'prepare-test', 'merge', 'verify-merged', 'test'))
    clap.add_argument('--config', type=Path, required=True)
    clap.add_argument('--resume', action='store_true')
    clap.add_argument('--wait-for-gpu', type=int, metavar='FREE_MIB',
                      help='wait for the GPU UUID in CUDA_VISIBLE_DEVICES before training')
    clap.add_argument('--workers', type=int, default=4, help='CPU workers for preparation')
    from scripts import aria
    from scripts.muq_command import add_parser
    aria.add_parser(subparsers)
    add_parser(subparsers)
    compact = subparsers.add_parser('compact', help='train or evaluate a dual-vector Routes v2 music model')
    compact.add_argument('action', choices=('train', 'status', 'test'))
    compact.add_argument('--config', type=Path, required=True)
    compact.add_argument('--resume', action='store_true', help='resume an interrupted training run')
    args = parser.parse_args()
    if args.command == 'aria':
        try:
            print(json.dumps(aria.execute(args), indent=2, allow_nan=False))
        except FileExistsError:
            parser.error("Choose a new output directory")
        except OSError:
            parser.error("Cannot read or write Aria files. Check directories and permissions.")
        except (KeyError, TypeError, RuntimeError):
            parser.error("Invalid Aria checkpoint or configuration")
        except ValueError as error:
            parser.error(str(error))
        return
    if args.command == 'compact':
        try:
            from scripts.compact_train import execute
            print(json.dumps(execute(args), indent=2, allow_nan=False))
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, ModuleNotFoundError) as error:
            parser.error(str(error))
        return
    if args.command == 'muq':
        from scripts.muq_command import execute
        try:
            print(json.dumps(execute(args), indent=2, allow_nan=False))
        except (OSError, KeyError, ValueError, ModuleNotFoundError) as error:
            parser.error(str(error))
        return
    if args.command == 'clap':
        from scripts.clap_data import execute
        print(json.dumps(execute(args), indent=2, allow_nan=False))
        return
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    try:
        if args.profile == 'hybrid':
            from scripts.music_hybrid import fit_hybrid
            model = fit_hybrid(args.dataset, args.axis, args.publisher)
        else:
            from scripts.music_metric import fit_metric
            model = fit_metric(args.dataset, args.profile, args.axis, args.publisher)
    except ModuleNotFoundError as error:
        if error.name != 'numpy':
            raise
        parser.error('Music training requires NumPy. Install requirements-music.txt.')
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    args.output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        # Link only after writing. Concurrent runs cannot clobber an existing result.
        os.link(temporary, args.output)
    except FileExistsError:
        parser.error(f'Output already exists: {args.output}')
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({'profile': args.profile, 'axis': args.axis, 'output': str(args.output)}))

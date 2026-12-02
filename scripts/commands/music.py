"""Fit music retrieval heads or CLAP/MERT rank fusion on the Oboro SBS dataset."""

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
    args = parser.parse_args()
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

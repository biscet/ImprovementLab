"""Export portable benchmark measurements or an aggregate draft review."""

import argparse
import json
from pathlib import Path

from scripts.benchmarking.portable import export
from scripts.benchmarking.summary import review
from scripts.coach_core.files import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="Local benchmark-measurements.jsonl")
    parser.add_argument(
        "--review", action="store_true",
        help="Write an aggregate draft review instead of OboroLabs samples",
    )
    args = parser.parse_args()
    try:
        measurements = read_rows(args.measurements)
        result = review(measurements) if args.review else export(measurements)
        encoded = json.dumps(result, indent=2, allow_nan=False)
    except (ValueError, KeyError, TypeError, OSError, OverflowError):
        parser.exit(2, "Unreadable or invalid benchmark measurements\n")
    print(encoded)

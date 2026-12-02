"""Export a complete matched benchmark for offline reporting with OboroLabs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from scripts.benchmarking.quality import output_quality
from scripts.benchmarking.timings import decode_steps
from scripts.coach_core.files import read_rows


PROFILES = ("no_draft", "parent", "candidate")


def export(measurements):
    grouped = {profile: {} for profile in PROFILES}
    cases = {}
    for row in measurements:
        profile = row["variant"]
        repeat = row["repeat"]
        if profile not in grouped or type(repeat) is not int or repeat not in (0, 1):
            raise ValueError("Unknown variant or repetition")
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError("Invalid case identifier")
        key = (cases.setdefault(row["id"], len(cases)), repeat)
        if key in grouped[profile]:
            raise ValueError("Duplicate observation")
        timings = row["timings"]
        steps = decode_steps(timings)
        if type(timings["cache_n"]) is not int or timings["cache_n"] != 0:
            raise ValueError("Unexpected prompt reuse")
        if type(timings["prompt_n"]) is not int or timings["prompt_n"] <= 0:
            raise ValueError("Invalid processed-token count")
        for value in (timings["prompt_ms"], row["wall_seconds"]):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid duration")
        digest = row["output_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Invalid output digest")
        content = row.get("content")
        if content is not None and (
            not isinstance(content, str) or hashlib.sha256(content.encode()).hexdigest() != digest
        ):
            raise ValueError("Recorded content and output digest disagree")
        quality = row.get("output_quality")
        if quality is None and isinstance(row.get("content"), str):
            quality = output_quality(row["content"])
        record = dict(
            profile=profile,
            phase="holdout",
            case=key[0],
            repeat=repeat,
            prompt_tokens=timings["prompt_n"],
            cached_tokens=0,
            output_tokens=timings["predicted_n"],
            decode_steps=steps,
            prefill_ms=timings["prompt_ms"],
            decode_ms=timings["predicted_ms"],
            wall_ms=row["wall_seconds"] * 1000,
        )
        if quality is not None:
            for field in ("empty_final", "repetition"):
                if type(quality[field]) is not bool:
                    raise ValueError("Invalid output quality flag")
                record[field] = quality[field]
        grouped[profile][key] = digest, record
    expected = {(case, repeat) for case in cases.values() for repeat in (0, 1)}
    if not expected or any(set(items) != expected for items in grouped.values()):
        raise ValueError("All cases need two measurements for each of the three variants")
    samples = []
    for key in sorted(expected):
        for profile in PROFILES:
            digest, record = grouped[profile][key]
            record["same_as_control"] = digest == grouped["no_draft"][key][0]
            record["same_as_parent"] = digest == grouped["parent"][key][0]
            samples.append(record)
    return {"schema": "runtime-measurements-v1", "excluded": 0, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="Local benchmark-measurements.jsonl")
    args = parser.parse_args()
    try:
        result = export(read_rows(args.measurements))
        encoded = json.dumps(result, indent=2, allow_nan=False)
    except (ValueError, KeyError, TypeError, OSError, OverflowError):
        parser.exit(2, "Unreadable or invalid benchmark measurements\n")
    print(encoded)

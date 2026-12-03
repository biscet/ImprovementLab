"""Compare speed and output consistency across measured variants."""

import statistics

from scripts.benchmarking.parity import compare, draft_counts, validate_evidence
from scripts.benchmarking.portable import PROFILES, export
from scripts.benchmarking.timings import decode_steps


def matching_outputs(records, reference):
    matches = 0
    for key, row in records.items():
        matches += row["output_sha256"] == reference[key]["output_sha256"]
    return matches


def median_speed_by_language(rows):
    medians = {}
    for language in ("ru", "en"):
        speeds = [
            row["timings"]["predicted_per_second"]
            for row in rows
            if row.get("language") == language
        ]
        medians[language] = statistics.median(speeds) if speeds else None
    return medians


def variant_summary(records, references):
    rows = list(records.values())
    tokens = sum(row["timings"]["predicted_n"] for row in rows)
    decode_seconds = sum(row["timings"]["predicted_ms"] for row in rows) / 1000
    wall_seconds = sum(row["wall_seconds"] for row in rows)
    steps = sum(decode_steps(row["timings"]) for row in rows)
    decode_tps = steps / decode_seconds if steps and decode_seconds else None

    return {
        "requests": len(rows),
        "draft": draft_counts(rows),
        "repeat_agreement": compare(
            (row, records[(key, 1)]) for (key, repeat), row in records.items() if repeat == 0
        ),
        "new_tokens": tokens,
        "timed_decode_steps": steps,
        "decode_tps": decode_tps,
        "wall_tps": tokens / wall_seconds,
        "same_as_parent": matching_outputs(records, references["parent"]),
        "same_as_no_draft": matching_outputs(records, references["no_draft"]),
        "median_tps_by_language": median_speed_by_language(rows),
    }


def review(measurements):
    """Assess paired runs and repeatability without disclosing local evidence."""
    measurements = list(measurements)
    # Validate the complete cold, three-variant, two-repeat grid before indexing.
    samples = export(measurements)["samples"]
    by_variant = {label: {} for label in PROFILES}
    for measurement in measurements:
        validate_evidence(measurement)
        key = (measurement["id"], measurement["repeat"])
        by_variant[measurement["variant"]][key] = measurement

    variants = {
        label: variant_summary(records, by_variant)
        for label, records in by_variant.items()
    }
    comparisons = {
        label: compare(
            (row, by_variant[label][key]) for key, row in by_variant["candidate"].items()
        )
        for label in ("no_draft", "parent")
    }
    evidence = [*comparisons.values(), *(v["repeat_agreement"] for v in variants.values())]
    parent, candidate = variants["parent"], variants["candidate"]
    matched = all(c["matched_work"] == c["pairs"] for c in evidence)
    timed = parent["decode_tps"] is not None and candidate["decode_tps"] is not None
    speedup = None
    if matched and timed:
        speedup = (candidate["decode_tps"] / parent["decode_tps"] - 1) * 100
    checks = {
        "matched_work": matched,
        "greedy_token_agreement": all(c["same_tokens"] == c["pairs"] for c in evidence),
        "text_agreement": all(c["same_text"] == c["pairs"] for c in evidence),
        "both_drafts_active": all(
            v["draft"]["requests_with_proposals"] == v["requests"] for v in (parent, candidate)
        ),
        "no_empty_or_repetitive_answers": all(
            s.get("empty_final") is False and s.get("repetition") is False for s in samples
        ),
        "decode_at_least_as_fast_as_parent": speedup is not None and speedup >= 0,
    }
    return {
        "test_tasks": len(by_variant["candidate"]) // 2,
        "repeats": 2,
        "variants": variants,
        "candidate_vs": comparisons,
        "longest_test_prompt_tokens": max(s["prompt_tokens"] for s in samples),
        "decode_speedup_vs_parent_percent": speedup,
        "review_checks": checks,
        "candidate_eligible_for_manual_review": all(checks.values()),
    }


def summarize(rows, measurements):
    result = review(measurements)
    if result["test_tasks"] != len(rows):
        raise ValueError("Benchmark measurements do not cover the holdout")
    return {
        **result,
        "max_new_tokens": 512,
        "candidate_installed": False,
        "context_note": "Results cover only the measured holdout prompts and continuations.",
    }

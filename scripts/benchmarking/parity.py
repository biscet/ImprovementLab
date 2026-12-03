"""Greedy sequence comparisons and native speculative decoding counters."""

import re
from itertools import zip_longest

from scripts.benchmarking.timings import decode_steps


def validate_evidence(row):
    digest = row.get("prompt_sha256")
    if digest is not None and (
        not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
    ):
        raise ValueError("Invalid prompt digest")
    ids = row.get("output_token_ids")
    if ids is not None and (
        not isinstance(ids, list)
        or len(ids) != row["timings"]["predicted_n"]
        or any(type(token) is not int or token < 0 for token in ids)
    ):
        raise ValueError("Invalid native output sequence")


def draft_counts(rows):
    reported = active = accepted = proposed = 0
    for row in rows:
        timings = row["timings"]
        if "draft_n" not in timings and "draft_n_accepted" not in timings:
            continue
        offered = timings.get("draft_n")
        taken = timings.get("draft_n_accepted")
        if type(offered) is not int or type(taken) is not int or not 0 <= taken <= offered:
            raise ValueError("Invalid draft counters")
        if row["variant"] == "no_draft" and offered:
            raise ValueError("Control generated draft proposals")
        reported += 1
        active += offered > 0
        proposed += offered
        accepted += taken
    return {
        "requests_with_counters": reported,
        "requests_with_proposals": active,
        "proposed": proposed if reported else None,
        "accepted": accepted if reported else None,
        "acceptance_rate": accepted / proposed if proposed else None,
    }


def work_signature(row):
    t = row["timings"]
    return row.get("prompt_sha256"), t["cache_n"], t["prompt_n"], t["predicted_n"], decode_steps(t)


def compare(pairs):
    """Return aggregate counts and a one-based position without exporting IDs."""
    checked = same_tokens = same_text = same_work = count = 0
    earliest = None
    for a, b in pairs:
        count += 1
        same_text += a["output_sha256"] == b["output_sha256"]
        same_work += a.get("prompt_sha256") is not None and work_signature(a) == work_signature(b)
        left, right = a.get("output_token_ids"), b.get("output_token_ids")
        if left is None or right is None:
            continue
        checked += 1
        if left == right:
            same_tokens += 1
            continue
        # A shorter sequence diverges at the first missing token.
        first = next(i for i, (x, y) in enumerate(zip_longest(left, right), 1) if x != y)
        earliest = min(first, earliest) if earliest is not None else first
    return {
        "pairs": count,
        "matched_work": same_work,
        "same_text": same_text,
        "token_pairs_checked": checked,
        "same_tokens": same_tokens,
        "earliest_difference_1based": earliest,
    }

"""Recover the number of timed decode steps from llama-server's native counters."""

import math


def decode_steps(timings):
    count = timings["predicted_n"]
    duration = timings["predicted_ms"]
    rate = timings["predicted_per_second"]
    if type(count) is not int or count < 1:
        raise ValueError("Invalid generated-token count")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in (duration, rate)):
        raise ValueError("Invalid native decode timing")
    # Some backends sample the first output token during prefill. The reported
    # native rate identifies which denominator the measured server used.
    observed = duration * rate / 1000
    if not math.isfinite(observed):
        raise ValueError("Invalid native decode denominator")
    steps = round(observed)
    if steps not in (count, count - 1) or abs(steps - observed) > 0.05:
        raise ValueError("Native decode count, time and rate disagree")
    return steps

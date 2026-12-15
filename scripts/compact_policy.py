"""Choose the next fine-tune from validation trajectories. No access to test metrics."""

import json
from pathlib import Path
from statistics import median

# optimizer multipliers apply AFTER the individual rounds' base learning-rate decay.
# A table row changes how examples already present in the training split are used.
BASE = {
    "semantic_lr": 1.0,
    "text_lr": 1.0,
    "align_audio": 2.0,
    "align_text": 1.6,
    "text_rank": 0.35,
    "distill": 0.53,
    "local": 0.27,
    "inverse": 0.21,
    "supervised": 0.17,
    "groups": [0.30, 0.23, 0.16, 0.19, 0.10, 0.02],
    "views": 0,
    "random_tracks": 10,
    "augment": 0.45,
}
MODES = {
    "base": {},
    # Improve audio alignment to the teacher across tracks beyond mined pairs.
    "audio": {
        "semantic_lr": 0.75,
        "text_lr": 0.35,
        "align_audio": 3.8,
        "inverse": 0.45,
        "supervised": 0.075,
        "random_tracks": 26,
    },
    # Reduce drift in the text tower on fixed MuQ embeddings.
    "text": {
        "semantic_lr": 0.65,
        "text_lr": 0.42,
        "align_text": 2.6,
        "text_rank": 0.72,
        "supervised": 0.115,
    },
    # Give tag groups more weight without changing group order, size or positive masks.
    "tags": {
        "semantic_lr": 0.70,
        "text_lr": 0.72,
        "groups": [0.23, 0.16, 0.33, 0.18, 0.08, 0.02],
        "supervised": 0.14,
    },
    # Preserve teacher ranking and avoid concentrating supervision on 125 captions.
    "ranking": {
        "semantic_lr": 0.82,
        "text_lr": 0.65,
        "distill": 1.05,
        "local": 0.48,
        "supervised": 0.09,
        "groups": [0.20, 0.20, 0.17, 0.19, 0.22, 0.02],
    },
    # Extra training-only windows get a separate soft consistency objective.
    "views": {
        "semantic_lr": 0.85,
        "text_lr": 0.45,
        "views": 16,
        "augment": 0.28,
        "supervised": 0.10,
        "align_audio": 2.7,
    },
}
OPTIONS = tuple(k for k in MODES if k != "base")


def read(p):
    return json.loads(Path(p).read_text())


def measures(v):
    if v["split"] != "validation" or v["captions"]["n"] != 36 or v["tags"]["n"] != 1244:
        raise ValueError("Policy requires the SBS validation split")
    return {
        "captions": v["captions"]["hits5"],
        "tags": v["tags"]["hits5"],
        "mrr": v["captions"]["mrr"],
        "audio": v["muq_audio_cosine"],
        "fixed_mrr": v["text_with_fixed_muq"]["mrr"],
        "fixed_hits": v["text_with_fixed_muq"]["hits5"],
    }


def outcome(d, preview=False):
    base = read(d / "baseline.json")
    winner = read(d / ("best.json" if preview else "verified.json"))
    rows = [
        json.loads(line)
        for line in (d / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    tail = [measures(r) for r in rows if r["event"] == "validation" and r["step"] > 12][
        -3:
    ]
    start = measures(base)
    chosen = measures(winner)
    if not tail:
        return None
    delta = {k: round(median(r[k] for r in tail) - start[k], 7) for k in start}
    prior = (
        read(d / "decision.json")
        if (d / "decision.json").exists()
        else {"mode": "base", "refinements": 0}
    )
    # Distinguish substantive wins from score movement in auxiliary metrics.
    gain = (
        winner["step"] > 0
        and winner["score"] > base["score"]
        and (
            chosen["captions"] > start["captions"]
            or chosen["tags"] >= start["tags"] + 2
            or chosen["mrr"] >= start["mrr"] + 0.003
        )
    )
    return {
        "round": int(d.name.split("-")[-1]),
        "mode": prior["mode"],
        "refinements": prior["refinements"],
        "samples": len(tail),
        "delta": delta,
        "gain": gain,
        "baseline": start,
        "selected": chosen,
    }


def choose(history, prefer=None):
    if not history:
        return "audio", 0, "no_history"
    last = history[-1]
    if last["gain"] and last["refinements"] < 2:
        return last["mode"], last["refinements"] + 1, "refine_gain"
    delta = last["delta"]
    text_down = delta["fixed_mrr"] <= -0.006 or delta["fixed_hits"] <= -1
    description_down = delta["captions"] < 0 or delta["mrr"] <= -0.004
    audio_down = delta["audio"] <= -0.002 and not text_down
    tag_down = delta["tags"] <= -3
    stalled = len(history) >= 2 and not any(h["gain"] for h in history[-2:])
    candidates = []
    if prefer in OPTIONS:
        candidates.append((prefer, "review"))
    if text_down:
        candidates.append(("text", "fixed_audio_text_regression"))
    if audio_down and description_down:
        candidates.append(("audio", "semantic_drift"))
    if tag_down:
        candidates.append(("tags", "tag_regression"))
    if stalled:
        candidates.append(("views", "plateau"))
    if description_down:
        candidates.append(("ranking", "description_regression"))
    if audio_down:
        candidates.append(("audio", "semantic_drift"))
    candidates.extend(
        (k, "explore") for k in ("ranking", "audio", "views", "tags", "text")
    )
    # Do not keep repeating an unsuccessful profile. On a plateau try fresh ones.
    avoid = {r["mode"] for r in history[-(3 if stalled else 1) :] if not r["gain"]}
    avoid.add(last["mode"])
    mode, reason = next((k, r) for k, r in candidates if k not in avoid)
    return mode, 0, reason


def decide(root, i, scale, preview=False):
    root = Path(root)
    if i in (0, 1):
        return {
            "round": i,
            "mode": "base",
            "refinements": 0,
            "reason": "initial",
            "previous": None,
            "base_lr_scale": scale,
            "params": BASE,
        }
    history = []
    for j in range(1, i):
        d = root / f"cycle-{j:02d}"
        if not (d / "verified.json").exists() and not (
            preview and (d / "best.json").exists()
        ):
            continue
        row = outcome(d, preview)
        if row:
            history.append(row)
    hint = root / f"review-{i:02d}.json"
    review = read(hint) if hint.exists() else {}
    prefer = review.get("prefer") if review.get("round") == i else None
    mode, n, reason = choose(history, prefer)
    hp = {**BASE, **MODES[mode]}
    for k in ("semantic_lr", "text_lr"):
        hp[k] = round(hp[k] * (0.8**n), 5)
    assert abs(sum(hp["groups"]) - 1) < 1e-8
    return {
        "round": i,
        "mode": mode,
        "refinements": n,
        "reason": reason,
        "previous": history[-1] if history else None,
        "prefer": prefer,
        "base_lr_scale": scale,
        "params": hp,
    }

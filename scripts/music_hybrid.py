"""Fit per-axis reciprocal rank fusion on frozen CLAP and MERT candidate ranks."""

import hashlib
import json
from pathlib import Path

import numpy as np


def _preferences(dataset, axis, splits):
    """Read judged pairs from the fixed SBS candidate lists for one retrieval axis."""
    folder = Path(dataset) / "profiles"
    feature_path = folder / "hybrid_features.npz"
    protocol_bytes = (folder / "hybrid_protocol.json").read_bytes()
    receipt = json.loads((folder / "hybrid_fit.json").read_text(encoding="utf-8"))
    checksum = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    if checksum != receipt["features_sha256"] or hashlib.sha256(protocol_bytes).hexdigest() != receipt["protocol_sha256"]:
        raise ValueError("Hybrid ranks or protocol differ from the SBS release receipt")
    protocol = json.loads(protocol_bytes)
    if protocol["components"] != ["clap", "mert"] or protocol["rrf_k"] != 20:
        raise ValueError("Expected CLAP and MERT reciprocal ranks with k=20")

    with np.load(feature_path, allow_pickle=False) as data:
        axis_rows = data["axis"] == axis
        labels = data["split"]
        groups = data["group_id"]
        # The two orientations of a listener judgment must stay in the same split.
        group_splits = set(zip(groups[axis_rows].tolist(), labels[axis_rows].tolist()))
        if len(group_splits) != len(set(groups[axis_rows])):
            raise ValueError("A Hybrid comparison group spans multiple splits")
        index = np.flatnonzero(axis_rows & np.isin(labels, splits))
        if not len(index):
            raise ValueError(f"No Hybrid comparisons for axis {axis!r} in {', '.join(splits)}")
        positive = data["preferred_position"][index]
        negative = data["less_preferred_position"][index]
        counts = data["candidate_count"][index]
        if (np.any(positive == negative) or np.any(positive < 0) or np.any(negative < 0)
                or np.any(positive >= counts) or np.any(negative >= counts)):
            raise ValueError("Invalid judged positions in the Hybrid candidate lists")
        gaps = []
        for model in protocol["components"]:
            ranks = data["rank_" + model]
            if np.any(counts > ranks.shape[1]):
                raise ValueError("Hybrid candidate count exceeds rank matrix width")
            pos = ranks[index, positive].astype(np.float64)
            neg = ranks[index, negative].astype(np.float64)
            if (not np.isfinite(pos).all() or not np.isfinite(neg).all()
                    or np.any(pos < 1) or np.any(neg < 1) or np.any(pos > counts) or np.any(neg > counts)):
                raise ValueError("Invalid component rank for a judged candidate")
            k = protocol["rrf_k"]
            gaps.append(1.0 / (k + pos) - 1.0 / (k + neg))

    return protocol, checksum, labels[index], groups[index], gaps


def _score(margins, groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    wins = margins > 1e-12
    ties = np.abs(margins) <= 1e-12
    return {
        "wins": int(wins.sum()),
        "ties": int(ties.sum()),
        "losses": int((~(wins | ties)).sum()),
        "accuracy": float(np.average(wins + 0.5 * ties, weights=weights)),
        "strict_accuracy": float(np.average(wins, weights=weights)),
    }


def fit_hybrid(dataset: Path, axis: str, publisher: str | None) -> dict:
    protocol, checksum, labels, groups, (clap, mert) = _preferences(dataset, axis, ["train", "validation"])
    grid = protocol["clap_share_grid"]
    default = protocol["baseline_clap_share"]
    if default != 0.5 or default not in grid or any(not 0 <= share <= 1 for share in grid):
        raise ValueError("Invalid Hybrid candidate weights in the training protocol")
    train = labels == "train"
    validation = labels == "validation"
    if not train.any() or not validation.any():
        raise ValueError(f"Hybrid training needs train and validation comparisons for {axis!r}")

    def accuracy(share, mask):
        margin = 2 * (share * clap[mask] + (1 - share) * mert[mask])
        return _score(margin, groups[mask])["accuracy"]

    train_scores = {a: accuracy(a, train) for a in grid}
    train_groups = len(set(groups[train]))
    validation_groups = len(set(groups[validation]))
    shortlist = [default]
    if train_groups >= protocol["minimum_train_groups"] and validation_groups >= protocol["minimum_validation_groups"]:
        ordered = sorted(grid, key=lambda a: (-train_scores[a], abs(a - default), a))
        shortlist = sorted({default, *ordered[:protocol["train_shortlist_size"]]})
    validation_scores = {a: accuracy(a, validation) for a in shortlist}
    share = min(shortlist, key=lambda a: (-validation_scores[a], abs(a - default), -train_scores[a], a))
    result = {
        "format": "oboro.music-rrf.v1",
        "profile": "hybrid",
        "axis": axis,
        "rrf_k": protocol["rrf_k"],
        "weights": {"clap": 2 * share, "mert": 2 * (1 - share)},
        "features_sha256": checksum,
        "dataset_credit": "Oboro. SBS-Music-Training",
        "selection": {
            "train_groups": train_groups,
            "validation_groups": validation_groups,
            "shortlist": shortlist,
            "clap_share": share,
            "validation_accuracy": validation_scores[share],
        },
    }
    if publisher:
        result["publisher"] = publisher
    return result

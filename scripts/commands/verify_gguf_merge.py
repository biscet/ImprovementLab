"""Verify the tensor bytes of a merged GGUF against a base and a target manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def verify(base, candidate, targets):
    if not isinstance(targets, dict) or not targets:
        raise ValueError("Expected tensor names mapped to their expected merged SHA-256 digests")
    if any(
        not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
        for value in targets.values()
    ):
        raise ValueError("Malformed target digest")
    reference = {tensor.name: tensor for tensor in base.tensors}
    merged = {tensor.name: tensor for tensor in candidate.tensors}
    if (
        len(reference) != len(base.tensors)
        or len(merged) != len(candidate.tensors)
        or reference.keys() != merged.keys()
        or not targets.keys() <= reference.keys()
    ):
        raise ValueError("Tensor inventory differs")
    changed = 0
    for name, old in reference.items():
        new = merged[name]
        if tuple(old.shape) != tuple(new.shape):
            raise ValueError("Tensor shape differs")
        old_hash = hashlib.sha256(old.data).hexdigest()
        new_hash = hashlib.sha256(new.data).hexdigest()
        if name in targets:
            if new_hash != targets[name]:
                raise ValueError("Target digest differs")
            changed += int(old_hash != new_hash or old.tensor_type != new.tensor_type)
        elif old.tensor_type != new.tensor_type or old_hash != new_hash:
            raise ValueError("Non-target tensor changed")
    return {
        "tensors": len(merged),
        "verified_targets": len(targets),
        "changed_targets": changed,
        "unchanged_non_targets": len(merged) - len(targets),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("targets", type=Path, help="JSON object of target name to expected digest")
    args = parser.parse_args()
    from gguf import GGUFReader

    result = verify(
        GGUFReader(args.base), GGUFReader(args.candidate), json.loads(args.targets.read_text())
    )
    print(json.dumps(result, indent=2))

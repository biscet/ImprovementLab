"""Reproduce the native Oboro Aria 1.1 Lite weights using a local Full checkpoint."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

# SHA-256 of compact JSON rows [name, dtype, shape] in lexical order.
# This pins the architecture while allowing new values after fine-tuning.
FULL_LAYOUT = "31d7f9eb67fdee409f9980d806dc2a73d385f70c608b777be29329d7ab5becbe"
WEIGHTS = "model.safetensors"
# The order selects which learned similarity head scores each request.
MODES = [
    "global", "drum_rhythm", "drum_timbre", "genre", "instrument", "kick_pattern",
    "kick_timbre", "melody", "mood_arousal", "mood_valence", "overall", "perceived_tempo", "vocals",
]


def add_parser(commands):
    parser = commands.add_parser("aria", help="derive and verify Oboro Aria 1.1 Lite offline")
    actions = parser.add_subparsers(dest="action", required=True)
    export = actions.add_parser("export-lite", help="create a new Lite checkpoint and verify it")
    verify = actions.add_parser("verify-lite", help="compare an existing Lite checkpoint with Full")
    for action in (export, verify):
        action.add_argument("--full", type=Path, required=True, help="native Aria 1.1 Full directory")
        action.add_argument("--full-sha256", help="expected SHA-256 of the Full model.safetensors file")
    export.add_argument("--output", type=Path, required=True, help="new directory for Lite")
    verify.add_argument("--lite", type=Path, required=True, help="native Aria 1.1 Lite directory")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checkpoint(directory):
    try:
        import numpy as np
        from safetensors import SafetensorError, safe_open
    except ImportError as error:
        raise ValueError("Install requirements-aria.txt for Aria export and verification") from error

    path = directory / WEIGHTS
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    try:
        with safe_open(path, framework="numpy") as source:
            metadata = source.metadata() or {}
            tensors = {key: source.get_tensor(key) for key in source.keys()}
    except SafetensorError as error:
        raise ValueError("Invalid Aria safetensors file") from error

    if not isinstance(config, dict) or not isinstance(config.get("audio_config"), dict):
        raise ValueError("Missing Aria audio configuration")
    if any(metadata.get(k) != (v if isinstance(v, str) else compact(v)) for k, v in config.items()):
        raise ValueError("Aria config.json disagrees with embedded metadata")
    if any(t.dtype not in (np.float16, np.float32) or not np.isfinite(t).all() for t in tensors.values()):
        raise ValueError("Expected finite native F16/F32 tensors")
    return config, metadata, tensors


def lite_from_full(directory):
    config, metadata, tensors = read_checkpoint(directory)
    required = {
        "model_type": "arc_o", "architecture": "arc_o", "architectures": ["OboroAria"],
        "model_name": "Oboro Aria 1.1", "repo_id": "oboro-ai/Oboro-Aria-1.1",
        "version": "1.1.0", "edition": "Full", "parameters": 66048107, "tensor_count": 605,
        "embedding_dim": 512, "sampling_rate": 48000, "window_seconds": 10,
        "description_share": 0.5, "language": ["en", "ru"], "license": "cc-by-nc-4.0",
        "automatic_russian": True, "natural_auto": False, "ru_vocabulary_size": 18013,
        "auxiliary_modes": ["melody_voice", "melody_song"],
        "tempo_hypotheses": 17, "passage_width": 10106,
    }
    if any(compact(config.get(k)) != compact(v) for k, v in required.items()):
        raise ValueError("Expected complete Oboro Aria 1.1 Full configuration")
    if (metadata.get("arc_o_format"), metadata.get("precision")) != ("1", "native"):
        raise ValueError("Expected native Oboro Aria 1.1 Full weights")
    if not isinstance(config.get("text_config"), dict) or config.get("modes") != MODES:
        raise ValueError("Incomplete Aria text configuration or music modes")
    if any(not metadata.get(k) for k in ("tokenizer", "processor", "ru_terms", "tokenizer_config")):
        raise ValueError("Incomplete Aria tokenizer, processor or Russian vocabulary")
    layout = [[key, "F" + str(t.itemsize * 8), list(t.shape)] for key, t in sorted(tensors.items())]
    if hashlib.sha256(compact(layout).encode()).hexdigest() != FULL_LAYOUT:
        raise ValueError("Unexpected Aria 1.1 Full tensor names, shapes or dtypes")

    # The English caption projection and Russian encoders still serve optional MuQ indexes.
    keep = {k: t for k, t in tensors.items() if k != "student_share" and not k.startswith("student.")}
    audio = config["audio_config"]
    if (audio.get("caption_encoder") != "BandRoutes-student" or audio.get("caption_dim") != 512
            or "optional_index" in audio or "routes_share" in audio):
        raise ValueError("Unexpected Full description branch")
    replacement = {"caption_encoder": ("optional_index", "Oboro-MuQ-SBS"),
                   "caption_dim": ("routes_share", 0.1)}
    changes = {
        "edition": "Lite", "parameters": 55451623, "tensor_count": len(keep), "description_share": 0.0,
        "audio_config": dict(replacement.get(k, (k, v)) for k, v in audio.items()),
    }
    config.update(changes)
    metadata.update({k: v if isinstance(v, str) else compact(v) for k, v in changes.items()})
    return config, metadata, keep


def write_lite(directory, expected):
    config, metadata, tensors = expected
    (directory / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    # Stable header order avoids the randomized metadata order of some writers.
    # Preserve dtype, scalar shapes and the exact floating-point representation.
    header = {"__metadata__": dict(sorted(metadata.items()))}
    offset = 0
    ordered = sorted(tensors.items(), key=lambda item: (-item[1].itemsize, item[0]))
    for key, t in ordered:
        header[key] = {"dtype": "F" + str(t.itemsize * 8), "shape": list(t.shape),
                       "data_offsets": [offset, offset + t.nbytes]}
        offset += t.nbytes
    encoded = compact(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with (directory / WEIGHTS).open("xb") as stream:
        stream.write(len(encoded).to_bytes(8, "little"))
        stream.write(encoded)
        for _, t in ordered:
            stream.write(t.tobytes())


def verify(directory, expected):
    config, metadata, keep = expected
    actual_config, actual_meta, actual = read_checkpoint(directory)
    if actual_config != config or actual_meta != metadata:
        raise ValueError("Lite configuration or embedded metadata differs from the expected conversion")
    if actual.keys() != keep.keys():
        raise ValueError("Unexpected or missing Lite tensors")
    for key, t in keep.items():
        candidate = actual[key]
        if t.dtype != candidate.dtype or t.shape != candidate.shape or t.tobytes() != candidate.tobytes():
            raise ValueError("Lite tensor dtype, shape or bytes differ from Full")
    return {"edition": "Lite", "parameters": config["parameters"], "verified_tensors": len(keep),
            "lite_sha256": sha256(directory / WEIGHTS)}


def execute(args):
    if args.full_sha256 is not None and not re.fullmatch(r"[a-fA-F0-9]{64}", args.full_sha256):
        raise ValueError("Full SHA-256 must contain exactly 64 hexadecimal characters")
    source_hash = sha256(args.full / WEIGHTS)
    if args.full_sha256 is not None and args.full_sha256.lower() != source_hash:
        raise ValueError("Full checkpoint SHA-256 mismatch")
    expected = lite_from_full(args.full)
    if args.action == "verify-lite":
        result = verify(args.lite, expected)
    else:
        target = args.output
        if target.exists() or target.is_symlink():
            raise FileExistsError("Choose a new output directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "lite"
            stage.mkdir()
            write_lite(stage, expected)
            result = verify(stage, expected)
            if target.exists() or target.is_symlink():
                raise FileExistsError("Choose a new output directory")
            stage.rename(target)
    return {"action": args.action, "full_sha256": source_hash, **result}

"""Index whole songs and overlapping passages with one local Oboro model.

    python route_index.py index --weights W --index music.npz ./music
    python route_index.py search --weights W --index music.npz --text "slow piano"
    python route_index.py search --weights W --index music.npz --audio a.wav --mode melody --start 15 --duration 8

Each passage has a music embedding for reference audio and a separate semantic
embedding for text. Mixed queries combine cosine scores from the two spaces.
Search works without the original library. Paths in the index are relative to the
indexed directory or common parent. All times are seconds from the start of the file.
"""

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from scripts.compact_data import MODES
from scripts.compact_model import restore

FORMAT = "oboro.route.v2"
RATE = 48_000
WINDOW = 10 * RATE
HOP = 5 * RATE
AUDIO = {".flac", ".wav", ".mp3", ".ogg", ".opus", ".aiff", ".aif", ".oga"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library(paths):
    tracks = set()
    for path in paths:
        if path.is_dir():
            tracks.update(
                p.resolve()
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in AUDIO
            )
        else:
            tracks.add(path.resolve(strict=True))
    if not tracks:
        raise ValueError("No audio files found")
    return sorted(tracks)


def window_starts(samples):
    # Uniform spacing avoids a near-duplicate tail when length % hop is small.
    last = max(0, samples - WINDOW)
    intervals = (last + HOP - 1) // HOP
    return np.linspace(0, last, intervals + 1).round().astype(np.int64)


def waveform(path, start=0.0, duration=None):
    with sf.SoundFile(path) as f:
        rate = f.samplerate
        offset = round(start * rate)
        if offset >= len(f):
            raise ValueError(f"Start is past the end of {path.name}")
        if offset:
            f.seek(offset)
        length = -1 if duration is None else round(duration * rate)
        y = f.read(length, dtype="float32", always_2d=True).mean(axis=1)
    if not len(y) or not np.isfinite(y).all():
        raise ValueError(f"Empty or invalid audio in {path.name}")
    if rate != RATE:
        g = math.gcd(rate, RATE)
        y = resample_poly(y, RATE // g, rate // g)
    return y


def unit(x):
    x = x.float()
    norm = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm < 1e-8).any():
        raise ValueError("Invalid or zero embedding")
    return x / norm


def encode(y, model, proc, args):
    starts = window_starts(len(y))
    music_rows, semantic_rows = [], []
    for i in range(0, len(starts), args.batch):
        clips = [y[j : j + WINDOW] for j in starts[i : i + args.batch]]
        # CLAP repeatpad repeats whole copies then pads the remainder with zeros.
        mel = proc(
            clips, sampling_rate=RATE, padding="repeatpad", return_tensors="pt"
        ).input_features
        music, semantic = model.embed_pair(mel.half().float().to(args.device))
        if music.shape != (len(clips), 512) or semantic.shape != music.shape:
            raise ValueError("Expected paired music and semantic vectors of width 512")
        music_rows.append(unit(music).cpu())
        semantic_rows.append(unit(semantic).cpu())
    return (
        torch.cat(music_rows),
        torch.cat(semantic_rows),
        starts / RATE,
        np.minimum(starts + WINDOW, len(y)) / RATE,
    )


def build(args, model, proc, fingerprint):
    paths = library(args.paths)
    target = args.index
    if target.suffix.lower() != ".npz":
        raise ValueError("--index requires an .npz file")
    if target.resolve() in paths or target.resolve() == args.weights.resolve():
        raise ValueError("The index must have its own path")
    if target.exists() and not args.replace:
        raise ValueError("Index already exists. Use --replace to rebuild it.")
    root = Path(os.path.commonpath([p.parent for p in paths]))
    if len(args.paths) == 1 and args.paths[0].is_dir():
        root = args.paths[0].resolve()
    songs, pieces, semantic_songs, semantic_pieces = [], [], [], []
    starts, ends, offsets, hashes = [], [], [0], []
    for path in paths:
        hashes.append(sha256(path))
        music, semantic, a, b = encode(waveform(path), model, proc, args)
        # Pool each space independently before applying any music-specific mode.
        songs.append(unit(music.mean(0)).numpy())
        semantic_songs.append(unit(semantic.mean(0)).numpy())
        pieces.append(music.numpy().astype(np.float16))
        semantic_pieces.append(semantic.numpy().astype(np.float16))
        starts.append(a)
        ends.append(b)
        offsets.append(offsets[-1] + len(music))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "index.npz"
        np.savez(
            stage,
            format=FORMAT,
            weights_sha256=fingerprint,
            paths=[os.path.relpath(p, root) for p in paths],
            file_sha256=hashes,
            songs=np.stack(songs),
            segments=np.concatenate(pieces),
            semantic_songs=np.stack(semantic_songs),
            semantic_segments=np.concatenate(semantic_pieces),
            offsets=np.asarray(offsets),
            starts=np.concatenate(starts),
            ends=np.concatenate(ends),
        )
        os.replace(stage, target)
    return {
        "index": str(target),
        "tracks": len(paths),
        "fragments": offsets[-1],
        "weights_sha256": fingerprint,
    }


def read_index(path, fingerprint):
    with np.load(path, allow_pickle=False) as pack:
        if pack["format"].item() != FORMAT:
            raise ValueError(
                "A dual-vector v2 index is required. Rebuild with --replace."
            )
        if pack["weights_sha256"].item() != fingerprint:
            raise ValueError(
                "Weights differ from the indexed model. Rebuild the index."
            )
        data = {
            k: pack[k]
            for k in (
                "paths",
                "file_sha256",
                "songs",
                "segments",
                "semantic_songs",
                "semantic_segments",
                "offsets",
                "starts",
                "ends",
            )
        }
    n, m = len(data["paths"]), len(data["segments"])
    offsets, a, b = data["offsets"], data["starts"], data["ends"]
    if not (
        n > 0
        and data["paths"].shape == data["file_sha256"].shape == (n,)
        and data["songs"].shape == data["semantic_songs"].shape == (n, 512)
        and data["segments"].shape == data["semantic_segments"].shape == (m, 512)
        and offsets.shape == (n + 1,)
        and offsets.dtype.kind == "i"
        and offsets[0] == 0
        and offsets[-1] == m
        and (np.diff(offsets) > 0).all()
        and a.shape == b.shape == (m,)
        and np.isfinite(b).all()
        and (a >= 0).all()
        and (b > a).all()
    ):
        raise ValueError("Malformed song or segment table")
    return data


def timestamp(seconds):
    minutes, ms = divmod(round(seconds * 1000), 60_000)
    return f"{minutes:02d}:{ms // 1000:02d}.{ms % 1000:03d}"


def search(args, model, tok, proc, fingerprint):
    data = read_index(args.index, fingerprint)
    keep = np.ones(len(data["songs"]), dtype=bool)
    query_audio = query_text = None
    if args.audio:
        if not args.include_self:
            keep = data["file_sha256"] != sha256(args.audio)
        wave = waveform(args.audio, args.start, args.duration)
        music = encode(wave, model, proc, args)[0]
        song = unit(music.mean(0, keepdim=True))
        query_audio = unit(model.mode(song.to(args.device), args.mode))[0]
    if args.text:
        v = tok([args.text], truncation=True, max_length=128, return_tensors="pt")
        t = torch.stack([v.input_ids, v.attention_mask], dim=1).to(args.device)
        query_text = unit(model.embed_text(t))[0]
    text_weight = args.text_weight if args.audio else 1.0
    if query_text is None:
        text_weight = 0.0

    def scores(music_vectors, semantic_vectors):
        results = []
        for offset in range(0, len(music_vectors), 2048):
            rows = slice(offset, offset + 2048)
            score = torch.zeros(len(music_vectors[rows]), device=args.device)
            if query_audio is not None and text_weight < 1:
                music = unit(torch.from_numpy(music_vectors[rows]).to(args.device))
                audio_scores = unit(model.mode(music, args.mode)) @ query_audio
                score += (1 - text_weight) * audio_scores
            if query_text is not None and text_weight > 0:
                semantic = unit(
                    torch.from_numpy(semantic_vectors[rows]).to(args.device)
                )
                score += text_weight * (semantic @ query_text)
            results.append(score.clamp(-1, 1).cpu().numpy())
        return np.concatenate(results)

    song_scores = scores(data["songs"], data["semantic_songs"])
    piece_scores = scores(data["segments"], data["semantic_segments"])
    offsets = data["offsets"]

    def fragment(track, j):
        a, b = float(data["starts"][j]), float(data["ends"][j])
        return {
            "file": str(data["paths"][track]),
            "start_s": a,
            "end_s": b,
            "time": f"{timestamp(a)} – {timestamp(b)}",
            "score": float(piece_scores[j]),
        }

    def top(values, mask):
        eligible = np.flatnonzero(mask)
        return eligible[np.argsort(-values[eligible], kind="stable")[: args.top]]

    tracks = []
    for i in top(song_scores, keep):
        lo, hi = offsets[i : i + 2]
        best = lo + int(piece_scores[lo:hi].argmax())
        tracks.append(
            {
                "file": str(data["paths"][i]),
                "score": float(song_scores[i]),
                "best_fragment": fragment(i, best),
            }
        )
    piece_keep = np.repeat(keep, np.diff(offsets))
    fragments = [
        fragment(np.searchsorted(offsets, j, side="right") - 1, j)
        for j in top(piece_scores, piece_keep)
    ]
    return {
        "mode": args.mode if args.audio else "semantic",
        "metric": "weighted_cosine" if args.audio and args.text else "cosine",
        "text_weight": text_weight,
        "excluded": int((~keep).sum()),
        "tracks": tracks,
        "fragments": fragments,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--weights", type=Path, required=True)
    common.add_argument("--index", type=Path, required=True)
    common.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    common.add_argument(
        "--batch", type=int, default=8, help="Audio windows per forward pass"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", parents=[common])
    index.add_argument(
        "--replace", action="store_true", help="Atomically replace an existing index"
    )
    index.add_argument(
        "paths", type=Path, nargs="+", help="Files or recursive directories"
    )
    query = commands.add_parser("search", parents=[common])
    query.add_argument("--audio", type=Path, help="Reference track or clip")
    query.add_argument("--start", type=float, default=0.0, help="Clip start in seconds")
    query.add_argument(
        "--duration", type=float, help="Clip duration in seconds, default to the end"
    )
    query.add_argument("--text", type=str.strip)
    query.add_argument(
        "--mode", choices=MODES, default="global", help="Similarity criterion for audio"
    )
    query.add_argument(
        "--text-weight", type=float, default=0.4, help="Text share in a combined query"
    )
    query.add_argument(
        "--include-self", action="store_true", help="Keep exact copies of the reference"
    )
    query.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.command == "search":
        if not args.audio and not args.text:
            parser.error("Provide --audio, --text, or both")
        if not args.audio and (
            args.start or args.duration is not None or args.mode != "global"
        ):
            parser.error("Clip bounds and audio modes require --audio")
        if args.top < 1 or not 0 <= args.text_weight <= 1:
            parser.error("Use --top >= 1 and a text weight in [0,1]")
        if not math.isfinite(args.start) or args.start < 0:
            parser.error("--start must be finite and nonnegative")
        if args.duration is not None and not 0 < args.duration < math.inf:
            parser.error("--duration must be finite and positive")
    try:
        fingerprint = sha256(args.weights)
        model, tok, proc = restore(args.weights)
        model.to(args.device).eval()
        if sha256(args.weights) != fingerprint:
            raise ValueError("Weights changed while loading. Retry.")
        if args.command == "index":
            result = build(args, model, proc, fingerprint)
        else:
            result = search(args, model, tok, proc, fingerprint)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

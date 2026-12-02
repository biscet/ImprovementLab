"""Train a resumable output-head LoRA from a local GLM-5 Next feature server."""

import argparse
import fcntl
import json
import math
from pathlib import Path
import signal

from scripts.coach_core.files import digest as sha256
from scripts.training.head_files import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument(
        "--base-sha", required=True, help="Expected SHA-256 of the entire base GGUF"
    )
    parser.add_argument(
        "--template",
        type=Path,
        required=True,
        help="Exact chat template served by the feature runtime",
    )
    parser.add_argument("--model-alias", required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=7200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--tokens-per-example", type=int, default=24)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--checkpoint-seconds", type=float, default=120)
    args = parser.parse_args()
    if (
        min(args.rank, args.round, args.microbatch) < 1
        or args.tokens_per_example < 2
        or args.max_tokens < 16
        or not all(
            math.isfinite(x) and x > 0 for x in (args.lr, args.seconds, args.checkpoint_seconds)
        )
    ):
        parser.error("Invalid rank, round, token limits, clock interval, or learning rate")
    from scripts.training.output_head import FeatureServer, Mix, load_head, run_round
    import torch

    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(args.base, args.base_sha)
        identity = dict(
            version=1,
            base_sha256=args.base_sha,
            train_sha256=sha256(args.data),
            template_sha256=sha256(args.template),
            seed=args.seed,
            rank=args.rank,
            lr=args.lr,
            max_tokens=args.max_tokens,
            device=args.device,
            tokens_per_example=args.tokens_per_example,
            microbatch=args.microbatch,
        )
        server = FeatureServer(
            args.server, args.base, args.model_alias, args.template.read_text(encoding="utf-8")
        )
        head, eos = load_head(args.base, torch.device(args.device))
        mix = Mix(args.data, args.seed)
        signals = []

        def request_stop(sig, frame):
            signals.append(sig)

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        report = run_round(args, head, eos, server, mix, identity, lambda: bool(signals))
        print(json.dumps(report, ensure_ascii=False))

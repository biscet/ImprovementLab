"""Validation-driven fine-tuning of Routes v2. Each round is separate."""

import copy
import json
import math
import os
import random
import shutil
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.coach_core.files import atomic_json, digest


def stamp(t=None):
    return datetime.fromtimestamp(
        time.time() if t is None else t, timezone.utc
    ).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def settings(cfg):
    """Round 0 forks Routes v1. Later rounds refine a Routes v2 export."""
    cfg = dict(cfg)
    i = cfg.setdefault("round", 0)
    if type(i) is not int or i < 0:
        raise ValueError("round must be a nonnegative integer")
    if i and Path(cfg["run"]).name != f"cycle-{i:02d}":
        raise ValueError(f"Use a run directory ending in cycle-{i:02d} for this round")
    scale = cfg.setdefault("lr_scale", max(0.01, 0.25 * 0.88 ** (i - 1)) if i else 1.0)
    if type(scale) not in (int, float) or not 0 < scale <= (0.25 if i else 1):
        raise ValueError(
            "Expected a positive lr_scale up to 0.25 for cycles or 1 for the initial run"
        )
    if (
        any(
            type(cfg[k]) is not int or cfg[k] < 1
            for k in ("seconds", "first_eval", "eval_s", "save_s")
        )
        or cfg["seconds"] > 3600
    ):
        raise ValueError(
            "Use positive integer intervals and a budget of at most 3600 seconds"
        )
    if not isinstance(cfg.get("smoke", False), bool):
        raise TypeError("smoke must be true or false")
    return cfg


def execute(args):
    cfg = read(args.config)
    run = Path(cfg["run"])
    root = Path(cfg["root"]).resolve()
    out = (root / run).resolve()
    if run.is_absolute() or root not in out.parents:
        raise ValueError("run must point to a subdirectory of root")
    if args.resume and args.action != "train":
        raise ValueError("--resume applies only to training")
    if args.action == "status":
        return read(out / "status.json")
    if not __debug__:
        raise RuntimeError("Run Python without -O to retain SBS consistency checks")
    import fcntl

    mask = os.umask(0o077)
    try:
        if args.action == "train" and not args.resume:
            out.mkdir(parents=True, exist_ok=True)
        with (out / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "test":
                return final(cfg, out)
            from scripts.compact_policy import decide

            cfg = settings(cfg)
            plan = out / "decision.json"
            if args.resume:
                if read(out / "status.json")["phase"] not in ("running", "interrupted"):
                    raise ValueError("Only interrupted or unfinished runs can resume")
                decision = read(plan)
            else:
                if any(p.name != "lock" for p in out.iterdir()):
                    raise FileExistsError("Use a new empty run directory")
                decision = decide(out.parent, cfg["round"], cfg["lr_scale"])
            return train(dict(cfg, adaptation=decision), out, args.resume)
    finally:
        os.umask(mask)


def final(cfg, out):
    from scripts.compact_data import Corpus
    from scripts.compact_learning import evaluate, prepare
    from scripts.compact_model import restore

    state = read(out / "status.json")
    if state["phase"] not in ("trained", "complete"):
        raise RuntimeError("Test only after training")
    recorded = read(out / "inputs.json")["cfg"]
    if any(recorded[key] != cfg[key] for key in ("root", "run", "dataset", "mel_dirs")):
        raise ValueError("Use the training configuration for held-out evaluation")
    path = out / "Oboro-SBS-Routes-v2-F16.safetensors"
    if digest(path) != read(out / "verified.json")["sha256"]:
        raise ValueError("Export no longer matches the verified checkpoint")
    model, tok, _ = restore(path)
    model = model.to("cuda")
    d = Corpus(cfg, tok, "cuda", final=True)
    prepare(d, cfg)
    report = evaluate(model, d)
    report.update(
        best_step=state["best_step"],
        sha256=digest(path),
        bytes=path.stat().st_size,
        finished_utc=stamp(),
    )
    atomic_json(out / "test.json", report)
    state.update(phase="complete", finished_utc=stamp(), test=report)
    atomic_json(out / "status.json", state)
    return state


def train(cfg, out, resume):
    import torch

    from scripts.compact_data import Corpus, identity
    from scripts.compact_learning import evaluate, optimize_batch, prepare, refresh
    from scripts.compact_model import build, export, restore

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    gpu = torch.cuda.get_device_name()
    if cfg.get("gpu", "") not in gpu:
        raise RuntimeError("Unexpected device " + gpu)
    latest = out / "latest.pt"
    output = out / "Oboro-SBS-Routes-v2-F16.safetensors"
    cap = int(cfg["seconds"])
    smoke = bool(cfg.get("smoke", False))
    if not resume and (out / "status.json").exists():
        raise FileExistsError("Refusing to overwrite an existing run")
    if resume and not latest.exists():
        raise FileNotFoundError("No saved state")
    fingerprint = []
    for key in ("init", "extra", "extra_emb", "bank"):
        checksum = digest(cfg[key])
        if checksum != cfg[key + "_sha256"]:
            raise RuntimeError("Set the matching SHA-256 for " + key)
        fingerprint.append(checksum)
    fingerprint.extend(identity(cfg))
    fingerprint.extend(
        digest(Path(__file__).with_name(k + ".py"))
        for k in (
            "compact_data",
            "compact_learning",
            "compact_model",
            "band_routes",
            "compact_train",
            "compact_policy",
        )
    )
    print("loading frozen teachers and student", stamp(), gpu, flush=True)
    if cfg["round"]:
        model, tok, _ = restore(Path(cfg["init"]))
        model.configure()
        source = "Routes v2"
    else:
        model, tok = build(cfg)
        source = "Routes v1"
    model = model.cuda()
    data = Corpus(cfg, tok, "cuda")
    # All teacher values are precomputed, only this network holds trainable parameters.

    prepare(data, cfg)

    groups_def = {
        "semantic_time": (model.semantic.time, 0.000022),
        "semantic_pool": (model.semantic.importance, 0.000075),
        "text_top": (model.text, 0.0000014),
        "text_projection": (model.tp, 0.000019),
        "semantic_readout": (model.semantic.readout, 0.000047),
    }
    groups = [
        [p for p in module.parameters() if p.requires_grad]
        for module, _ in groups_def.values()
    ]
    group_names = list(groups_def)
    hp = cfg["adaptation"]["params"]
    lr = [
        r * cfg["lr_scale"] * hp["text_lr" if k.startswith("text_") else "semantic_lr"]
        for k, (_, r) in groups_def.items()
    ]
    assert all(groups) and sum(map(len, groups)) == len(
        {id(p) for p in model.parameters() if p.requires_grad}
    )
    assert not any(
        p.requires_grad
        for module in (model.audio, model.heads)
        for p in module.parameters()
    )
    shadow = copy.deepcopy(model).eval()
    ema_pairs = [
        (dst, src)
        for dst, src in zip(shadow.parameters(), model.parameters())
        if src.requires_grad
    ]
    shadow.requires_grad_(False)
    ema_dst, ema_src = map(list, zip(*ema_pairs))
    opt = torch.optim.AdamW(
        [{"params": g, "lr": r} for g, r in zip(groups, lr)],
        weight_decay=0.027,
        eps=1e-8,
    )
    params = [p for g in groups for p in g]
    count = sum(p.numel() for p in model.parameters())
    initial = {
        "parameters": count,
        "audio_parameters": sum(p.numel() for p in model.audio.parameters()),
        "audio_init": source + ", music frozen, semantic tail fine-tuned",
        "semantic_parameters": sum(p.numel() for p in model.semantic.parameters()),
        "extra_queries": data.extra_count,
        "extra_tracks": data.extra_tracks,
        "vectors": [512, 512],
        "negatives_per_step": 40,
        "mining_gallery": data.n,
        "text_init": source + ", last 2 layers + text projection trainable",
        "init_sha256": cfg["init_sha256"],
        "round": cfg["round"],
        "mode": cfg["adaptation"]["mode"],
        "peak_lr": dict(zip(group_names, lr)),
        "lr_scale": cfg["lr_scale"],
        "architecture": "oboro-sbs-routes-v2",
        "track_views": len(data.has_alt),
        "focus": ["global", "drum_rhythm", "melody", "instrument", "captions", "tags"],
        "optimized": sum(p.numel() for p in params),
        "train_audio": data.n,
        "train_text": len(data.q),
        "triplets": sum(map(len, data.tri.values())),
        "gpu": gpu,
        "teachers": ["Oboro-MuQ-SBS", "Oboro-SBS-Compact"],
        "budget_s": cap,
        "seed": seed,
    }
    owner = out / "status.json"

    if not resume:
        atomic_json(out / "decision.json", cfg["adaptation"])
        atomic_json(out / "inputs.json", dict(**initial, sha256=fingerprint, cfg=cfg))

    def event(kind, **values):
        entry = json.dumps(dict(utc=stamp(), event=kind, **values), allow_nan=False)
        with (out / "metrics.jsonl").open("a") as h:
            h.write(entry + "\n")
        print(entry, flush=True)

    def save():
        tmp = latest.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "ema": shadow.state_dict(),
                "optimizer": opt.state_dict(),
                "rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
                "step": step,
                "best": best,
                "best_step": best_step,
                "start": start,
                "end": end,
                "last_val": last_val,
                "fingerprint": fingerprint,
                "cfg": cfg,
            },
            tmp,
        )
        os.replace(tmp, latest)

    def status(phase):
        now = time.time()
        mark = {
            **initial,
            "phase": phase,
            "step": step,
            "started_utc": stamp(start),
            "deadline_utc": stamp(end),
            "updated_utc": stamp(now),
            "elapsed_s": round(now - start, 2),
            "remaining_s": max(0, round(end - now, 2)),
            "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20),
            "best_step": best_step,
            "best_score": best,
            "last_validation": last_val,
            "loss": losses,
            "checkpoint_step": saved_step,
        }
        atomic_json(owner, mark)
        return mark

    def validate():
        nonlocal best, best_step, last_val
        # Compare exactly the precision served by the FP16 export to the parent.
        result = evaluate(copy.deepcopy(shadow).half().float(), data)
        result["step"] = step
        if step == 0:
            best, best_step = result["score"], 0
            if cfg["round"]:
                # Preserve the parent file hash and its indexes on a no-gain cycle.
                tmp = output.with_suffix(".tmp")
                shutil.copyfile(cfg["init"], tmp)
                tmp.replace(output)
            else:
                export(shadow, cfg, output)
            atomic_json(out / "best.json", result)
            atomic_json(out / "baseline.json", result)
            event("baseline", **result)
            last_val = result
            model.training_mode()
            return
        reference = read(out / "baseline.json")
        # A v1 fork starts with identical vectors and must select a trained
        # semantic branch. Refinement cycles may retain their v2 parent.
        if cfg["round"] == 0:
            improved = best_step == 0 or result["score"] > best
        else:
            improved = (
                result["score"] > best + 0.00001
                and result["captions"]["hits5"] >= reference["captions"]["hits5"]
                and result["tags"]["hits5"] >= reference["tags"]["hits5"]
            )

        if improved:
            export(shadow, cfg, output)
            best = result["score"]
            best_step = step
            atomic_json(out / "best.json", result)
        # Save branch-specific recovery points without changing which model gets tested.
        if not smoke and step > 0:
            reserve = out / "selection"
            reserve.mkdir(exist_ok=True)
            quality = {
                "text": result["captions"]["mrr"]
                + 0.5 * result["captions"]["hits5"] / result["captions"]["n"],
                "tags": result["tags"]["hits5"] / result["tags"]["n"],
            }
            for key, metric in quality.items():
                meta = reserve / (key + ".json")
                if not meta.exists() or metric > read(meta)["metric"]:
                    dest = reserve / (key + ".safetensors")
                    if improved:
                        link = reserve / (key + ".link")
                        link.unlink(missing_ok=True)
                        os.link(output, link)
                        os.replace(link, dest)
                    else:
                        export(shadow, cfg, dest)
                    atomic_json(meta, {"metric": metric, "validation": result})
        last_val = result
        event("validation", improved=improved, **result)
        model.training_mode()

    stop = [False]

    def request_stop(*_):
        stop[0] = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    last_val = {"step": -1}
    losses = {}
    if resume:
        chk = torch.load(latest, map_location="cpu", weights_only=True)
        if chk["fingerprint"] != fingerprint or chk["cfg"] != cfg:
            raise RuntimeError("Inputs changed")
        model.load_state_dict(chk["model"])
        shadow.load_state_dict(chk["ema"])
        opt.load_state_dict(chk["optimizer"])
        step, best, best_step, start, end, last_val = (
            chk[k] for k in ("step", "best", "best_step", "start", "end", "last_val")
        )

        random.setstate(chk["rng"])
        torch.set_rng_state(chk["torch_rng"])
        torch.cuda.set_rng_state(chk["cuda_rng"])
        del chk
        refresh(model, data)
        model.training_mode()
    else:
        step = 0
        best = -1.0
        best_step = -1
        model.training_mode()
        event("initialized", **initial)
        refresh(model, data)
        validate()
        torch.cuda.synchronize()
        start = time.time()
        end = start + cap
    saved_step = step if resume else -1
    status("running")
    next_eval = start + cfg["first_eval"] if not resume else time.time() + cfg["eval_s"]
    next_save = time.time() + cfg["save_s"]
    next_log = time.time() + 15
    totals = torch.zeros(9, device="cuda")
    n = 0
    names = [
        "total",
        "audio_muq",
        "text_muq",
        "fixed_retrieval",
        "all_train_retrieval",
        "live_candidates",
        "inverse",
        "positive_nll",
        "human_nll",
    ]
    while time.time() < end and not stop[0] and (not smoke or step < 12):
        progress = min(1.0, max(0.0, (time.time() - start) / cap))
        factor = 0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * progress))
        for j, (g, r) in enumerate(zip(opt.param_groups, lr)):
            warm = min(1.0, (step + 1) / (300 if j in (2, 3) else 120))
            # Small conservative updates to the pretrained blocks.
            g["lr"] = r * factor * (warm if not smoke else 0.25)
        opt.zero_grad(set_to_none=True)
        loss, stats = optimize_batch(model, data, step)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if not torch.isfinite(stats).all():
            raise FloatingPointError("Nonfinite loss")
        if step == 0:
            checks = [
                float(
                    torch.stack(
                        [p.grad.norm() for p in group if p.grad is not None]
                    ).norm()
                )
                for group in groups
            ]
            if min(checks) <= 0 or not all(math.isfinite(x) for x in checks):
                raise RuntimeError("Missing branch gradients")
            event("gradient_check", groups=group_names, norms=checks)
        opt.step()
        # Exponential averaging of trainable weights only, including the text tower.
        with torch.no_grad():
            torch._foreach_lerp_(ema_dst, ema_src, max(0.005, 2.0 / (step + 2)))
        step += 1
        totals += stats
        n += 1
        now = time.time()
        if now >= next_log or step in (1, 12) or smoke:
            losses = {
                k: round(float(v), 6) for k, v in zip(names, (totals / n).tolist())
            }
            event(
                "train",
                step=step,
                seconds=round(now - start, 2),
                loss=losses,
                gradient_norm=round(float(norm), 5),
            )
            status("running")
            totals.zero_()
            n = 0
            next_log = now + 30
        if step == 12 and not smoke:
            validate()
            status("running")
        if smoke and step >= 12:
            break
        if now >= next_eval and now < end - 35:
            validate()
            refresh(model, data)
            next_eval = time.time() + cfg["eval_s"]
            status("running")
        if step == 12 or now >= next_save:
            save()
            saved_step = step
            next_save = time.time() + cfg["save_s"]
            status("running")
    torch.cuda.synchronize()
    event("updates_stopped", step=step, elapsed=round(time.time() - start, 2))
    if not stop[0] and step > 0 and last_val["step"] != step:
        validate()
    save()
    saved_step = step
    if stop[0]:
        return status("interrupted")
    if step < 1 or (smoke and step < 12):
        raise RuntimeError("Budget expired before the required updates")
    if smoke:
        reloaded = torch.load(latest, map_location="cpu", weights_only=True)
        assert reloaded["step"] == 12
        model.load_state_dict(reloaded["model"], strict=True)
        shadow.load_state_dict(reloaded["ema"], strict=True)
        assert all(
            torch.isfinite(v).all()
            for v in shadow.state_dict().values()
            if v.is_floating_point()
        )
        opt.load_state_dict(reloaded["optimizer"])
        del reloaded
        small, tokenizer, processor = restore(output)
        assert processor.sampling_rate == 48000
        assert data.tokens(data.evtext[:4]).size(0) == 4
        for txt in data.evtext[:4]:
            assert tokenizer(txt).input_ids == tok(txt).input_ids
        result = evaluate(small.cuda(), data)
        assert output.stat().st_size < 200_000_000
        assert torch.isfinite(torch.tensor(result["score"]))
        assert result["music_semantic_max_delta"] > 0
        event("export_check", bytes=output.stat().st_size, score=result["score"])
        return status("smoke_complete")
    check, _, _ = restore(output)
    for k, v in check.state_dict().items():
        if k.startswith(("audio.", "heads.")) and not torch.equal(
            v, model.state_dict()[k].cpu()
        ):
            raise RuntimeError("Frozen weights changed")
    actual = evaluate(check.cuda(), data)
    actual["step"] = best_step
    chosen = read(out / "best.json")
    for k in ("per_axis", "tags"):
        if actual[k] != chosen[k]:
            raise RuntimeError("Export replay mismatch: " + k)
    for k, v in chosen["captions"].items():
        if not math.isclose(actual["captions"][k], v, rel_tol=0.0, abs_tol=1e-7):
            raise RuntimeError("Export rank mismatch: " + k)
    if abs(actual["score"] - chosen["score"]) > 1e-7:
        raise RuntimeError("Export score mismatch")
    atomic_json(out / "verified.json", dict(**actual, sha256=digest(output)))
    status("trained")
    return {
        "phase": "trained",
        "step": step,
        "best_step": best_step,
        "deadline_utc": stamp(end),
    }

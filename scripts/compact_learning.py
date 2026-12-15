"""Soft cross-modal retrieval, paired ranking and teacher-neighborhood transfer."""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.compact_data import AXES, rowbank


def pick(x, n):
    return x[torch.randint(len(x), (n,), device=x.device)]


def augment(mel):
    # Small time and frequency masks with per-window mean fill. Never applied in evaluation.
    n = len(mel)
    f = torch.arange(mel.shape[-1], device=mel.device)[None, :]
    t = torch.arange(mel.shape[-2], device=mel.device)[None, :]
    maskf = (f - torch.randint(0, 64, (n, 1), device=mel.device)).abs() < torch.randint(
        0, 4, (n, 1), device=mel.device
    )
    maskt = (
        t - torch.randint(0, 1001, (n, 1), device=mel.device)
    ).abs() < torch.randint(0, 46, (n, 1), device=mel.device)
    mask = maskt[:, None, :, None] | maskf[:, None, None, :]
    return torch.where(mask, mel.mean((2, 3), keepdim=True), mel)


FOCUS = ("drum_rhythm", "melody", "instrument")


@torch.no_grad()
def prepare(d, cfg):
    # Hold the validation teachers apart. No teacher row from validation can be sampled by optimize_batch.
    d.eval_muq = rowbank(
        d.root / "muq" / "teacher.npz", ["audio"], d.evalids, d.device
    )["audio"]
    if d.stage == "test":
        return
    with np.load(Path(cfg["bank"]), allow_pickle=False) as b:
        if b["ids"].tolist() != d.trainids + d.evalids:
            raise ValueError("Parent order changed")
        d.parent = torch.from_numpy(b["audio"][: d.n].copy()).to(d.device)
        d.old_text = torch.from_numpy(b["text"]).to(d.device)

    if d.parent.shape != d.muq.shape or d.old_text.shape != (d.base_text, 512):
        raise ValueError("Wrong parent audio or text bank dimensions")
    if any(
        x.dtype != torch.float32 or not torch.isfinite(x).all()
        for x in (d.parent, d.old_text)
    ):
        raise ValueError("Parent vectors must be finite float32 values")
    d.has_alt = torch.where(d.alt[:, 0] >= 0)[0]
    assert len(d.has_alt) > 0
    d.music_ref = None
    d.hp = cfg["adaptation"]["params"]
    assert len(d.xtok) == len(d.q) == len(d.positive)
    assert d.positive.shape[1] == d.n and int(d.positive.sum(1).max()) < d.n - 24
    print(
        "training-only",
        d.n,
        "prompts",
        len(d.q),
        "expanded",
        d.extra_count,
        "additional sources",
        d.extra_tracks,
        flush=True,
    )


@torch.no_grad()
def refresh(model, d):
    assert d.stage == "validation" and d.n == 10027 and d.ids[: d.n] == d.trainids
    model.eval()
    cache = torch.cat([model.for_text(x) for x in d.mel[: d.n].split(64)])
    assert cache.shape == (d.n, 512) and torch.isfinite(cache).all()
    assert (cache.norm(dim=-1) - 1).abs().max() < 1.0e-4
    d.cache = cache
    model.training_mode()


def kl(logits, ref, temp):
    return F.kl_div(
        F.log_softmax(logits / temp, dim=1),
        F.softmax(ref / temp, dim=1),
        reduction="batchmean",
    )


def positive_nll(logits, positive, temp):
    return -torch.logsumexp(
        F.log_softmax(logits / temp, dim=1).masked_fill(~positive, -1e4), dim=1
    )


def cosine_loss(a, b):
    return 1 - (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1).mean()


@torch.no_grad()
def sample_prompts(d, kind, n):
    pool = d.pools[kind]
    ix = pool[torch.randperm(len(pool), device=d.device)[:n]]
    # Select a known positive track per query uniformly. All valid matches remain masked.
    match = d.positive[ix].float().multinomial(1).flatten()
    return torch.stack([ix, match], 1)


@torch.no_grad()
def mine(v, positive, cache):
    # Recompute top predictions over the current 10,027-row training index.
    sim = v @ cache.T
    nearest = sim.masked_fill(positive, -torch.inf).topk(20, dim=1).indices
    # Draw two distinct confusers per description, one per other prompt.
    order = torch.rand(nearest.shape, device=v.device).argsort(1)
    picked = nearest.gather(1, order[:, :2])
    if positive.gather(1, picked).any():
        raise ValueError("Positive among hard negatives")
    return torch.cat([picked[:, 0], picked[:6, 1]])


def optimize_batch(model, d, step):
    hp = d.hp
    groups = [
        ("caption", 6),
        ("synthetic", 9),
        ("tag", 6),
        ("expanded", 8),
        ("descriptive", 4),
        ("weak", 1),
    ]
    pairs = torch.cat([sample_prompts(d, k, n) for k, n in groups])
    prompts, match = pairs.unbind(1)
    pos = d.positive[prompts]
    tok = d.xtok[prompts]
    v = model.embed_text(tok[:, :, : int(tok[:, 1].sum(1).max())])
    q = d.q[prompts]
    hard = mine(v.detach(), pos, d.cache)
    # Live updates cover both the known matches and model-specific high-scoring mistakes.
    random_ids = torch.randint(d.n, (hp["random_tracks"],), device=d.device)
    ids = torch.unique(torch.cat([match, hard, random_ids]))
    mel = d.mel[ids].float()
    noisy = random.random() < hp["augment"]
    if noisy:
        mel = augment(mel)
    z = model.for_text(mel)
    if step == 0:
        print(
            "mining",
            len(prompts),
            "prompts",
            len(hard),
            "mined",
            len(ids),
            "live tracks, 0 known positive collisions",
            flush=True,
        )
    full = d.cache.index_copy(0, ids, z)
    scores = v @ full.T
    teacher = q @ d.muq.T
    hit = positive_nll(scores, pos, 0.042)
    parts = hit.split([n for _, n in groups])
    supervised = sum(w * p.mean() for w, p in zip(hp["groups"], parts))
    # Graded relevance reduces the penalty for unlabeled but plausible neighbors.
    distill = kl(scores, teacher, 0.040)
    local = kl(v @ z.T, q @ d.muq[ids].T, 0.040)
    audio = cosine_loss(z, d.muq[ids]) + 0.27 * cosine_loss(z, d.parent[ids])
    text = cosine_loss(v, q) + 0.22 * cosine_loss(v[:21], d.old_text[prompts[:21]])
    text_rank = kl(v @ d.muq.T, teacher, 0.038)
    panel = pick(d.q, 768)
    inverse = kl(z @ panel.T, d.muq[ids] @ panel.T, 0.040)
    loss = (
        hp["align_audio"] * audio
        + hp["align_text"] * text
        + hp["text_rank"] * text_rank
        + hp["distill"] * distill
        + hp["local"] * local
        + hp["inverse"] * inverse
        + hp["supervised"] * supervised
    )
    if hp["views"]:
        # Additional crops are not inserted into the centered retrieval cache.
        track = pick(d.has_alt, hp["views"])
        col = torch.randint(2, (len(track),), device=d.device)
        view = d.alt[track, col]
        if step == 0:
            assert int(view.min()) >= 0 and int(view.max()) < len(d.views)
        alt = model.for_text(d.views[view].float())
        loss = loss + 0.32 * cosine_loss(alt, d.muq[track])
    # Update after the differentiable gallery copy. Refresh all rows at each validation.
    with torch.no_grad():
        alpha = 0.15 if noisy else 0.52
        d.cache[ids] = F.normalize(d.cache[ids].lerp(z.detach(), alpha), dim=1)
    return loss, torch.stack(
        [
            loss,
            audio,
            text,
            text_rank,
            distill,
            local,
            inverse,
            supervised,
            parts[0].mean(),
        ]
    ).detach()


@torch.no_grad()
def evaluate(model, d, batch=64):
    model.eval()
    pairs = [model.embed_pair(mel) for mel in d.mel[d.n :].split(batch)]
    a = torch.cat([p[0] for p in pairs])
    sem = torch.cat([p[1] for p in pairs])
    if not torch.isfinite(sem).all():
        raise FloatingPointError("Nonfinite semantics")
    delta = float((a - sem).abs().max())
    separation = float((a * sem).sum(-1).mean())
    q = torch.cat(
        [
            model.embed_text(tok[:, :, : int(tok[:, 1].sum(1).max())])
            for tok in d.evaltokens.split(batch)
        ]
    )
    if not torch.isfinite(a).all() or not torch.isfinite(q).all():
        raise FloatingPointError("Nonfinite predictions")
    by_axis = {}
    glob = model.mode(a, "global")
    for axis, idx in d.evtri.items():

        def count(z, idx=idx):
            anchor, pos, neg = z[idx].unbind(1)
            return int(((anchor * pos).sum(-1) > (anchor * neg).sum(-1)).sum())

        by_axis[axis] = {
            "n": len(idx),
            "correct": count(model.mode(a, axis)),
            "general": count(glob),
        }
    macro = sum(row["correct"] / row["n"] for row in by_axis.values()) / len(AXES)
    global_macro = sum(row["general"] / row["n"] for row in by_axis.values()) / len(
        AXES
    )
    count = len(d.targets)
    sim = q[:count] @ sem[d.gallery].T
    target = sim.gather(1, d.targets[:, None])
    before = torch.arange(sim.shape[1], device=d.device)[None, :] < d.targets[:, None]
    ranks = 1 + ((sim > target) | ((sim == target) & before)).sum(1)
    tag_top = (q[count:] @ sem.T).topk(5, dim=1).indices
    tag_hits = int(d.tagpos.gather(1, tag_top).any(1).sum())
    mrr = float(ranks.float().reciprocal().mean())
    hit = int((ranks <= 5).sum())

    focus = sum(by_axis[k]["correct"] / by_axis[k]["n"] for k in FOCUS) / len(FOCUS)
    global_focus = (
        sum(
            by_axis[k]["general"] / by_axis[k]["n"]
            for k in ("genre", "overall", "vocals", "instrument")
        )
        / 4
    )
    teacher_sim = (sem * d.eval_muq).sum(1).mean().item()
    fixed = q[:count] @ d.eval_muq[d.gallery].T
    fixed_t = fixed.gather(1, d.targets[:, None])
    fixed_rank = 1 + ((fixed > fixed_t) | ((fixed == fixed_t) & before)).sum(1)
    # Fixed before training. Only the validation score selects a checkpoint.
    score = (
        0.33 * hit / count
        + 0.30 * mrr
        + 0.22 * tag_hits / len(tag_top)
        + 0.10 * float(fixed_rank.float().reciprocal().mean())
        + 0.05 * teacher_sim
    )
    if d.stage == "validation":
        frozen = {k: (r["correct"], r["general"]) for k, r in by_axis.items()}
        if d.music_ref is None:
            d.music_ref = frozen
        if d.music_ref != frozen:
            raise RuntimeError("Frozen music path changed")
    return {
        "split": d.stage,
        "score": score,
        "music_semantic_mean_cosine": separation,
        "music_semantic_max_delta": delta,
        "focus_macro": focus,
        "global_focus": global_focus,
        "muq_audio_cosine": teacher_sim,
        "text_with_fixed_muq": {
            "n": count,
            "hits5": int((fixed_rank <= 5).sum()),
            "mrr": float(fixed_rank.float().reciprocal().mean()),
        },
        "macro": macro,
        "global_macro": global_macro,
        "per_axis": by_axis,
        "captions": {
            "n": count,
            "gallery": len(d.gallery),
            "hits1": int((ranks <= 1).sum()),
            "hits5": hit,
            "hits10": int((ranks <= 10).sum()),
            "mrr": mrr,
        },
        "tags": {"n": len(tag_top), "hits5": tag_hits, "gallery": len(a)},
    }

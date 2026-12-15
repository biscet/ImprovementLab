"""One split for audio, captions, and frozen teachers. Do not select on test."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.coach_core.files import digest

AXES = (
    "drum_rhythm",
    "drum_timbre",
    "genre",
    "instrument",
    "kick_pattern",
    "kick_timbre",
    "melody",
    "mood_arousal",
    "mood_valence",
    "overall",
    "perceived_tempo",
    "vocals",
)
MODES = ("global",) + AXES


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def valid(x):
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return x


def rowbank(path, keys, ids, device):
    with np.load(path, allow_pickle=False) as d:
        mapping = {x: j for j, x in enumerate(d["ids"].tolist())}
        if len(mapping) != len(d["ids"]):
            raise ValueError("Duplicate IDs")
        order = np.asarray([mapping[x] for x in ids])
        out = {}
        for key in keys:
            v = valid(
                torch.from_numpy(d[key][order]).to(device=device, dtype=torch.float32)
            )
            if v.shape != (len(ids), 512) or (v.norm(dim=1) < 1e-7).any():
                raise ValueError(key)
            out[key] = F.normalize(v)
    return out


class Corpus:
    def __init__(self, cfg, tokenizer, device, final=False):
        self.device = device
        self.root = Path(cfg["root"])
        p = Path(cfg["dataset"]) / "profiles"
        items = {r["id"]: r for r in read(p / "items.jsonl")}
        self.part = {k: r["split"] for k, r in items.items()}
        caption = read(p / "caption_adaptation" / "text_pairs.jsonl")
        by = {}
        for r in caption:
            i = r["item_id"]
            if items[i]["split"] != "test":
                raise ValueError("Unexpected caption assignment")
            for field in ("item_id", "artist_component", "text_group"):
                if by.setdefault((field, r[field]), r["split"]) != r["split"]:
                    raise ValueError("Shared caption group")
            self.part[i] = r["split"]
        hashes = {}
        for i, k in self.part.items():
            if hashes.setdefault(items[i]["sha256"], k) != k:
                raise ValueError("Audio hash crosses splits")
        stage = "test" if final else "validation"
        self.stage = stage
        self.trainids = (
            sorted(i for i, v in self.part.items() if v == "train") if not final else []
        )
        self.evalids = sorted(i for i, v in self.part.items() if v == stage)
        self.n = len(self.trainids)
        self.ids = self.trainids + self.evalids
        self.idx = idx = {k: i for i, k in enumerate(self.ids)}
        self.nval = len(self.evalids)
        assert self.nval == (2413 if final else 2154) and self.n == (
            0 if final else 10027
        )
        trip = defaultdict(list)
        for r in read(p / "audio_triplets.jsonl"):
            keys = [r["anchor"], r["positive"], r["negative"]]
            split = r["split"]
            if split not in (("test",) if final else ("train", stage)):
                continue
            if {self.part[i] for i in keys} != {split}:
                continue
            base = 0 if split == "train" else self.n
            trip[split, r["axis"]].append([idx[i] - base for i in keys])

        def triples(s):
            return {
                k: torch.tensor(trip[s, k], device=device, dtype=torch.long)
                for k in AXES
            }

        self.evtri = triples(stage)
        assert sum(map(len, self.evtri.values())) == (3594 if final else 3652)
        content = load(self.root / "text" / "data.json")
        ev = content["eval"][stage]
        expected = [(r["item_id"], r["text"]) for r in caption if r["split"] == stage]
        assert expected == [(r["id"], r["text"]) for r in ev]
        pairs = read(p / "text_pairs.jsonl")
        gallery = {
            r["item_id"]
            for r in pairs
            if r["split"] == stage and r["kind"] != "validated_human_caption"
        }
        gallery.update(r["id"] for r in ev)
        gallery = sorted(gallery)
        assert len(gallery) == (2095 if final else 1956) and all(
            self.part[i] == stage for i in gallery
        )
        self.gallery = torch.tensor([idx[i] - self.n for i in gallery], device=device)
        self.targets = torch.tensor([gallery.index(r["id"]) for r in ev], device=device)
        # A query may have many correct audio IDs. Group equal tag prompts.
        tagsets = defaultdict(set)
        taglabel = {}
        for r in pairs:
            if (
                r["kind"] != "validated_human_caption"
                and r["split"] == stage
                and self.part[r["item_id"]] == stage
            ):
                tagsets[r["text_group"]].add(idx[r["item_id"]] - self.n)
                taglabel.setdefault(r["text_group"], r["text"])
        tags = sorted(tagsets)
        self.evtext = [r["text"] for r in ev] + [taglabel[k] for k in tags]
        self.tagpos = torch.zeros(len(tags), self.nval, dtype=torch.bool, device=device)
        for j, t in enumerate(tags):
            self.tagpos[j, list(tagsets[t])] = True
        self.tokenizer = tokenizer
        self.evaltokens = self.tokens(self.evtext)
        if not final:
            self.tri = triples("train")
            assert sum(map(len, self.tri.values())) == 17757
            self.muq = rowbank(
                self.root / "muq" / "teacher.npz", ["audio"], self.trainids, device
            )["audio"]
            rows = content["rows"]
            with np.load(self.root / "text" / "muq_text.npz", allow_pickle=False) as d:
                q = valid(torch.from_numpy(d["general"]).to(device))
                tag = valid(torch.from_numpy(d["tags"]).to(device))
            assert q.shape == tag.shape == (len(rows), 512)
            self.base_text = len(rows)
            fresh = load(Path(cfg["extra"]))
            assert len(rows) == 6347 and len(fresh) > 0
            train_set = set(self.trainids)
            if any(
                not x["ids"] or not set(x["ids"]) <= train_set for x in rows + fresh
            ):
                raise ValueError("Every training text must match training tracks only")
            assert len({x["text"] for x in fresh}) == len(fresh)
            assert not ({x["text"] for x in fresh} & set(self.evtext))
            with np.load(cfg["extra_emb"], allow_pickle=False) as extra:
                more = valid(torch.from_numpy(extra["general"]).float().to(device))
            assert more.shape == (len(fresh), 512)
            assert (more.norm(dim=1) - 1).abs().max() < 1.0e-4
            rows = rows + [dict(x, kind="expanded") for x in fresh]
            self.extra_count = len(fresh)
            self.extra_tracks = len({i for r in fresh for i in r["ids"]})
            q = torch.cat([q, more])
            self.xtok = self.tokens([r["text"] for r in rows])
            self.q = F.normalize(q)
            self.pools = {}
            self.paired = {}
            for kind in ("tag", "caption", "synthetic", "expanded"):
                ids = [i for i, r in enumerate(rows) if r["kind"] == kind]
                self.pools[kind] = torch.tensor(ids, device=device)
                self.paired[kind] = torch.tensor(
                    [(j, idx[i]) for j in ids for i in rows[j]["ids"]], device=device
                )
                assert self.paired[kind][:, 1].max() < self.n
            for kind, sources in (
                ("weak", {"human_unverified"}),
                ("descriptive", {"train_human_caption_excerpt", "jamendo_synthetic"}),
            ):
                self.pools[kind] = torch.tensor(
                    [i for i, r in enumerate(rows) if r.get("source") in sources],
                    device=device,
                )
            assert (
                len(self.pools["weak"]) == 18 and len(self.pools["descriptive"]) == 220
            )
            self.pools["expanded"] = torch.tensor(
                [
                    i
                    for i, r in enumerate(rows)
                    if r["kind"] == "expanded" and r["source"].startswith("synthetic_")
                ],
                device=device,
            )
            ts = self.pools["tag"]
            self.q[ts] = F.normalize(0.35 * q[ts] + 0.65 * tag[ts])
            self.positive = torch.zeros(
                (len(rows), self.n), dtype=torch.bool, device=device
            )
            for y in self.paired.values():
                self.positive[y[:, 0], y[:, 1]] = True
            variants = defaultdict(list)
            for i, r in enumerate(rows):
                if r["kind"] == "tag":
                    variants[r["group"]].append(i)
            for indexes in variants.values():
                if len(indexes) > 1:
                    self.positive[indexes] = self.positive[indexes].any(0)
            assert self.positive.any(1).all()
        # Preload only the selected splits. First crop is always the centered view.
        self.mel = torch.empty(
            (len(self.ids), 1, 1001, 64), device=device, dtype=torch.float16
        )
        self.alt = torch.full((self.n, 2), -1, dtype=torch.long, device="cpu")
        paths = []
        for i in self.ids:
            filename = items[i]["sha256"] + ".npy"
            path = next(
                (x for d in cfg["mel_dirs"] if (x := Path(d) / filename).is_file()),
                None,
            )
            if path is None:
                raise ValueError("Mel cache missing for " + i)
            paths.append(path)
        # Keep the two alternate training views in GPU memory only if present.
        nalt = sum(
            2
            for path in paths[: self.n]
            if np.load(path, mmap_mode="r", allow_pickle=False).shape[0] == 3
        )
        self.views = torch.empty(
            (nalt, 1, 1001, 64), device=device, dtype=torch.float16
        )
        offset = 0
        for start in range(0, len(paths), 128):
            a = []
            b = []
            for j, path in enumerate(paths[start : start + 128], start):
                v = np.load(path, allow_pickle=False)
                if v.shape[1:] != (1, 1001, 64) or len(v) not in (1, 3):
                    raise ValueError("Mel layout")
                a.append(v[0])
                if j < self.n and len(v) == 3:
                    self.alt[j, 0] = offset + len(b)
                    self.alt[j, 1] = offset + len(b) + 1
                    b.extend([v[1], v[2]])
            self.mel[start : start + len(a)].copy_(torch.from_numpy(np.stack(a)))
            if b:
                self.views[offset : offset + len(b)].copy_(
                    torch.from_numpy(np.stack(b))
                )
                offset += len(b)
        assert offset == nalt
        self.alt = self.alt.to(device)
        for chunk in (self.mel, self.views):
            for batch in chunk.split(512):
                valid(batch)
        print(
            "corpus",
            self.n,
            self.nval,
            len(self.targets),
            "alt_views",
            nalt,
            flush=True,
        )

    def tokens(self, texts):
        v = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        return torch.stack([v.input_ids, v.attention_mask], dim=1).to(self.device)


def identity(cfg):
    root = Path(cfg["root"])
    paths = [
        root / "muq" / "teacher.npz",
        root / "text" / "data.json",
        root / "text" / "muq_text.npz",
    ]
    paths += [
        Path(cfg["dataset"]) / "profiles" / n
        for n in (
            "items.jsonl",
            "audio_triplets.jsonl",
            "text_pairs.jsonl",
            "caption_adaptation/text_pairs.jsonl",
        )
    ]
    return [digest(p) for p in paths]

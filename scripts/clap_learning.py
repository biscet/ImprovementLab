"""Learn low-rank CLAP audio updates while keeping the text space fixed."""

import random
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + 2.0 * self.up(self.down(F.dropout(x, 0.05, self.training)))
        return y

    @torch.no_grad()
    def merged(self):
        self.base.weight.addmm_(self.up.weight, self.down.weight, alpha=2.0)
        return self.base


def attach(model, rank):
    model.requires_grad_(False).eval()
    modules = {}
    for name, layer in list(model.named_modules()):
        last_stages = name.startswith(('audio_model.audio_encoder.layers.2.',
                                       'audio_model.audio_encoder.layers.3.'))
        if (last_stages and name.endswith(('.attention.self.query', '.attention.self.value'))
                or name in ('audio_projection.linear1', 'audio_projection.linear2')):
            branch = LowRank(layer, rank)
            parent, attr = name.rsplit('.', 1)
            setattr(model.get_submodule(parent), attr, branch)
            modules[name] = branch
    if len(modules) != 18:
        raise ValueError('Expected 16 attention and 2 projection LoRA targets for unfused CLAP')
    return modules


def merge(model, modules):
    for name, branch in modules.items():
        parent, attr = name.rsplit('.', 1)
        setattr(model.get_submodule(parent), attr, branch.merged())
    return model.eval()


def pair_index(rows):
    positives = defaultdict(set)
    for uid, text in rows:
        positives[uid].add(text)
    return positives


def positive_mask(ids, labels, positives, device):
    return torch.tensor([[text in positives[i] for text in labels] for i in ids],
                        dtype=torch.bool, device=device)


def contrastive_loss(logits, mask):
    # Distribute probability over every known positive in each direction.
    def direction(values, matches):
        target = matches.float() / matches.sum(dim=1, keepdim=True)
        return -(target * values.log_softmax(1)).sum(1).mean()
    return (direction(logits, mask) + direction(logits.T, mask.T)) / 2


def features(paths, ids, device, augment=False):
    batch = []
    for uid in ids:
        views = np.load(paths[uid], allow_pickle=False)
        view = views[random.randrange(len(views))] if augment else views[0]
        if augment:
            # Small time and frequency masks without shifting tempo or pitch.
            for axis, max_width in ((1, 38), (2, 3)):
                width = random.randint(0, max_width)
                start = random.randint(0, view.shape[axis] - width)
                if width:
                    view.swapaxes(0, axis)[start:start + width] = -70
        batch.append(view)
    return torch.from_numpy(np.stack(batch)).to(device, dtype=torch.float32)


def caption_batches(tokenizer, splits):
    labels = sorted({t for part in splits.values() for _, t in part['pairs']})
    for start in range(0, len(labels), 64):
        texts = labels[start:start + 64]
        tokens = tokenizer(texts, padding=True, return_tensors='pt')
        if tokens.input_ids.shape[1] > 77:
            raise ValueError('SBS captions must fit the 77-token CLAP text profile')
        yield texts, tokens


@torch.no_grad()
def text_bank(model, tokenizer, splits, device):
    bank = {}
    for texts, tokens in caption_batches(tokenizer, splits):
        embedding = model.get_text_features(input_ids=tokens.input_ids.to(device),
                                            attention_mask=tokens.attention_mask.to(device))
        bank.update(zip(texts, embedding.unbind()))
    return bank


def margin(embeddings):
    a, p, n = embeddings.reshape(-1, 3, embeddings.size(-1)).unbind(1)
    return (a * (p - n)).sum(-1)


class Objective:
    def __init__(self, model, modules, bank, paths, train, batch_size, device):
        self.model, self.modules, self.bank = model, modules, bank
        self.paths, self.device, self.size = paths, device, batch_size
        self.pairs = train['pairs']
        self.positives = pair_index(self.pairs)
        self.by_axis = defaultdict(list)
        for row in train['triplets']:
            self.by_axis[row[-1]].append(row)
        self.axes = list(self.by_axis)
        if len(self.pairs) < batch_size or len({t for _, t in self.pairs}) < 2:
            raise ValueError('Need a complete text batch with distinct captions')

    def __call__(self, step):
        captions = step % 3 != 2
        if captions:
            rows = random.sample(self.pairs, self.size)
            ids, labels = zip(*rows)
            mask = positive_mask(ids, labels, self.positives, self.device)
        else:
            rows = [random.choice(self.by_axis[random.choice(self.axes)])
                    for _ in range(self.size // 3)]
            ids = [uid for row in rows for uid in row[:3]]
        x = features(self.paths, ids, self.device, augment=True)
        # Compute a frozen reference without allocating a second copy of CLAP.
        for branch in self.modules.values():
            branch.enabled = False
        with torch.no_grad():
            reference = self.model.get_audio_features(input_features=x)
        for branch in self.modules.values():
            branch.enabled = True
            branch.train()
        audio = self.model.get_audio_features(input_features=x)
        preservation = 1 - (reference * audio).sum(1).mean()
        if captions:
            text = torch.stack([self.bank[t] for t in labels])
            primary = contrastive_loss(50 * (audio @ text.T), mask)
        else:
            primary = F.softplus((0.03 - margin(audio)) * 10).mean()
        return primary + 0.5 * preservation


@torch.no_grad()
def evaluate(model, bank, paths, validation, size, device, query_groups=None):
    model.eval()
    positives = pair_index(validation['pairs'])
    axes = defaultdict(list)
    for a, p, n, axis in validation['triplets']:
        axes[axis].append((a, p, n))
    ids = sorted(set(positives) | {i for rows in axes.values() for row in rows for i in row})
    vectors = {}
    for start in range(0, len(ids), size):
        batch = ids[start:start + size]
        audio = model.get_audio_features(input_features=features(paths, batch, device))
        vectors.update(zip(batch, audio.unbind()))
    gallery = sorted(positives)
    queries = sorted({t for _, t in validation['pairs']})
    aud = torch.stack([vectors[i] for i in gallery])
    text = torch.stack([bank[t] for t in queries])
    scores = text @ aud.T
    if not torch.isfinite(scores).all():
        raise ValueError('Nonfinite retrieval scores')
    top = scores.topk(min(5, len(gallery)), dim=1).indices.tolist()
    matched = {t: any(t in positives[gallery[i]] for i in row) for t, row in zip(queries, top)}
    recall = sum(matched.values()) / len(queries)
    per_axis = {}
    for axis, rows in axes.items():
        diff = margin(torch.stack([vectors[i] for row in rows for i in row]))
        if not torch.isfinite(diff).all():
            raise ValueError('Nonfinite triplet margins')
        per_axis[axis] = (diff > 0).float().mean().item()
    macro = sum(per_axis.values()) / len(per_axis)
    result = {'score': (recall + macro) / 2, 'text_hit_at_5': recall, 'queries': len(queries),
              'gallery': len(gallery), 'triplet_macro': macro, 'axes': per_axis}
    if query_groups is not None:
        result['hits'] = sum(matched.values())
        result['groups'] = {}
        for name, group in query_groups.items():
            subset = set(group)
            if subset:
                count = sum(matched[t] for t in subset)
                result['groups'][name] = {'queries': len(subset), 'hits': count,
                                         'text_hit_at_5': count / len(subset)}
    return result

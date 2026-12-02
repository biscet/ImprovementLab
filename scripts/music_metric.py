"""Fit an Oboro SBS-Music-Training retrieval metric on a frozen encoder bank."""

import json
from pathlib import Path

import numpy as np

from scripts.coach_core.files import digest, read_rows


SPLITS = ('train', 'validation', 'test')
PENALTIES = (1.0, 0.1, 0.01, 0.001)
TOLERANCE = 1e-8


def load_bank(root, profile, card):
    key = profile.replace('-', '_')
    bank = root / 'encoder_bank' / (key + '.npz')
    checksum = digest(bank)
    if profile == 'muq':
        receipt_path = bank.with_suffix('.json')
    else:
        filename = 'provenance_worker.json' if profile in ('mert', 'clap') else 'provenance.json'
        receipt_path = bank.parent / filename
    if profile != 'custom':
        receipt = json.loads(receipt_path.read_text())
        if profile == 'muq':
            expected = (receipt['repository'], receipt['revision'], receipt['output_sha256'])
        else:
            model = receipt['models'][key]
            expected = (model['repo'], model['revision'], model['file_sha256'])
        if expected != (card['id'], card['revision'], checksum):
            raise ValueError(f'Encoder identity or bank checksum differs from {receipt_path.name}')
    with np.load(bank, allow_pickle=False) as archive:
        ids = archive['ids'].tolist()
        raw = archive['vectors']
        if raw.dtype.kind != 'f':
            raise ValueError('Expected floating-point audio embeddings')
        vectors = raw.astype(np.float64)
    if not ids or not all(isinstance(item, str) and item for item in ids):
        raise ValueError('Bank ids must be nonempty strings')
    if len(set(ids)) != len(ids) or vectors.shape != (len(ids), card['dimension']):
        raise ValueError('Duplicate bank IDs or incompatible vector shape')
    norm = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError('Expected finite, nonzero audio embeddings')
    vectors /= norm[:, None]
    return {item: index for index, item in enumerate(ids)}, vectors, checksum


def read_examples(root, axis, indices):
    partitions = {}
    groups = {}
    for item in read_rows(root / 'items.jsonl'):
        item_id, split = item['id'], item['split']
        if item_id in partitions or split not in SPLITS:
            raise ValueError(f'Duplicate item or unknown split for {item_id}')
        partitions[item_id] = split
        if item.get('group'):
            group = (item.get('source'), item['group'])
            if groups.setdefault(group, split) != split:
                raise ValueError(f'Source group crosses splits for {item_id}')
    if indices.keys() != partitions.keys():
        raise ValueError('Bank and item manifest cover different IDs')

    examples = {'train': [], 'validation': []}
    judgments = {}
    for row in read_rows(root / 'triplets.jsonl'):
        if row['axis'] != axis:
            continue
        split = row['split']
        ids = (row['anchor'], row['positive'], row['negative'])
        if split not in SPLITS or len(set(ids)) != 3 or any(partitions.get(i) != split for i in ids):
            raise ValueError('Triplet contains missing, repeated or cross-split items')
        if split == 'test':
            continue
        anchor, positive, negative = (indices[i] for i in ids)
        if axis == 'overall':
            # MTAT publishes both orientations of the same human judgment.
            judgment = row.get('comparison_id')
            if not judgment:
                raise ValueError('Overall similarity requires comparison_id')
            first, second = sorted((anchor, positive))
            canonical = (first, second, negative)
            if judgment in judgments:
                if judgments[judgment] != canonical:
                    raise ValueError(f'Inconsistent listener judgment {judgment}')
                continue
            judgments[judgment] = canonical
            examples[split].extend((canonical, (second, first, negative)))
        else:
            examples[split].append((anchor, positive, negative))
    if not all(examples.values()):
        raise ValueError(f'Axis {axis!r} requires both train and validation triplets')
    return examples


def margins(triplets, vectors):
    anchor, positive, negative = np.asarray(triplets).T
    return (vectors[anchor] - vectors[negative]) ** 2 - (vectors[anchor] - vectors[positive]) ** 2


def accuracy(features, weights, overall):
    margin = features @ weights
    if overall:
        pairs = margin.reshape(-1, 2)
        ties = np.sum(np.abs(pairs) <= TOLERANCE, axis=1)
        return float(np.mean(np.where(pairs.min(axis=1) < -TOLERANCE, 0, 1 / (1 + ties))))
    return float(np.mean((margin > TOLERANCE) + 0.5 * (np.abs(margin) <= TOLERANCE)))


def projected_fit(features, penalty, curvature):
    """Accelerated projected gradient descent on regularized logistic ranking loss."""
    count, dimension = features.shape
    regularizer = penalty / dimension
    step = 1 / max(curvature + regularizer, 1e-12)
    weights = np.ones(dimension)
    lookahead = weights.copy()
    acceleration = 1.0
    coordinates = np.arange(1, dimension + 1)
    for _ in range(300):
        wrong = np.exp(-np.logaddexp(0, features @ lookahead))
        gradient = regularizer * (lookahead - 1) - (features.T @ wrong) / count
        proposal = lookahead - step * gradient
        # Euclidean projection onto nonnegative coordinates summing to dimension.
        ordered = np.sort(proposal)[::-1]
        cutoffs = (np.cumsum(ordered) - dimension) / coordinates
        offset = cutoffs[np.flatnonzero(ordered > cutoffs)[-1]]
        updated = np.maximum(0, proposal - offset)
        if np.max(np.abs(updated - weights)) < 1e-7:
            return updated
        next_acceleration = (1 + np.sqrt(1 + 4 * acceleration ** 2)) / 2
        lookahead = updated + (acceleration - 1) / next_acceleration * (updated - weights)
        weights, acceleration = updated, next_acceleration
    return weights


def fit_metric(dataset: Path, profile: str, axis: str, publisher: str | None) -> dict:
    card = json.loads((dataset / 'profiles' / (profile + '.json')).read_text())
    if card['profile'] != profile or not card['id'] or not card['revision'] or card['dimension'] < 1:
        raise ValueError('Missing or inconsistent encoder profile identity')
    root = dataset / 'extensions' / 'meertens_field' if profile == 'muq' else dataset
    indices, vectors, checksum = load_bank(root, profile, card)
    examples = read_examples(root, axis, indices)
    train = margins(examples['train'], vectors)
    validation = margins(examples['validation'], vectors)
    overall = axis == 'overall'
    weights = np.ones(vectors.shape[1])
    scale = max(float(np.median(np.abs(train @ weights))), 1e-4)
    train /= scale
    curvature = float(np.linalg.eigvalsh(train.T @ train / len(train))[-1]) / 4
    best = accuracy(validation, weights, overall)
    candidates = {'uniform': best}
    selected = None
    for penalty in PENALTIES:
        candidate = projected_fit(train, penalty, curvature)
        score = accuracy(validation, candidate, overall)
        candidates[str(penalty)] = score
        if score > best + 1e-10:
            selected, weights, best = penalty, candidate, score

    return {
        'format': 'oboro.music-metric.v1', 'profile': profile, 'axis': axis,
        'publisher': publisher, 'dataset_credit': card.get('dataset_credit') if profile == 'custom' else 'Oboro. SBS-Music-Training',
        'encoder': card['id'], 'encoder_revision': card['revision'],
        'items_sha256': digest(root / 'items.jsonl'), 'triplets_sha256': digest(root / 'triplets.jsonl'),
        'bank_sha256': checksum, 'weights': weights.astype(np.float32).tolist(),
        'selection': {
            'train_units': len(train) // (2 if overall else 1),
            'validation_units': len(validation) // (2 if overall else 1),
            'train_margin_scale': scale, 'selected_lambda': selected,
            'validation_by_candidate': candidates,
        },
    }

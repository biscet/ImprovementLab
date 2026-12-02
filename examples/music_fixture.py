"""Generate a small synthetic embedding bank for the music train and test CLIs."""

import argparse
import json
from pathlib import Path

import numpy as np


def write_jsonl(path, records):
    with path.open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record) + '\n')


def create(root):
    root.mkdir(parents=True, exist_ok=False)
    (root / 'encoder_bank').mkdir()
    (root / 'profiles').mkdir()
    items, triplets, vectors = [], [], []
    for split, count, offset in [('train', 24, 0), ('validation', 8, 24), ('test', 8, 32)]:
        for number in range(offset, offset + count):
            phase = number * 0.6
            contour = np.array([np.sin(phase), np.cos(phase)])
            color = 2 * np.array([np.cos(phase * 2), np.sin(phase * 2)])
            # Positive keeps the contour; negative keeps the stronger nuisance signal.
            features = [np.r_[contour, color], np.r_[contour, -color], np.r_[-contour, color]]
            row = {'axis': 'melody', 'split': split, 'source': 'synthetic'}
            for role, vector in zip(('anchor', 'positive', 'negative'), features):
                item = f'{number}-{role}'
                items.append({'id': item, 'split': split, 'source': 'synthetic', 'group': str(number)})
                row[role] = item
                vectors.append(vector / np.linalg.norm(vector))
            triplets.append(row)
    write_jsonl(root / 'items.jsonl', items)
    write_jsonl(root / 'triplets.jsonl', triplets)
    np.savez(root / 'encoder_bank' / 'custom.npz',
             ids=[item['id'] for item in items], vectors=np.array(vectors, dtype=np.float32))
    card = {'profile': 'custom', 'id': 'synthetic-fixture', 'revision': '1',
            'dimension': 4, 'dataset_credit': 'Model Improvement Lab synthetic example'}
    (root / 'profiles' / 'custom.json').write_text(json.dumps(card, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='new dataset directory to create')
    create(parser.parse_args().directory)

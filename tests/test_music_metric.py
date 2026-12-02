import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'Install NumPy to test music training')
class MusicTrainingTest(unittest.TestCase):
    def test_training_through_cli_and_split_checks(self):
        from examples.music_fixture import create

        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            create(root)
            output = root.parent / 'head.json'
            command = [sys.executable, str(repo / 'coach.py'), 'music', 'train',
                       '--dataset', str(root), '--profile', 'custom', '--axis', 'melody',
                       '--publisher', 'Example', '--output', str(output)]
            subprocess.run(command, capture_output=True, check=True)
            model = json.loads(output.read_text())
            self.assertEqual(model['format'], 'oboro.music-metric.v1')
            self.assertEqual(model['publisher'], 'Example')
            self.assertAlmostEqual(sum(model['weights']), 4, places=5)
            self.assertEqual(model['selection']['train_units'], 24)
            self.assertEqual(model['selection']['validation_units'], 8)
            self.assertEqual(model['selection']['validation_by_candidate']['uniform'], 0)
            self.assertIsNotNone(model['selection']['selected_lambda'])
            rows = list(map(json.loads, (root / 'triplets.jsonl').read_text().splitlines()))
            test = next(row for row in rows if row['split'] == 'test')
            test['positive'], test['negative'] = test['negative'], test['positive']
            output.unlink()
            (root / 'triplets.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n')
            subprocess.run(command, capture_output=True, check=True)
            self.assertEqual(model['weights'], json.loads(output.read_text())['weights'])
            output.unlink()
            rows[0]['positive'] = test['positive']
            (root / 'triplets.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n')
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('cross-split', result.stderr)
            self.assertFalse(output.exists())

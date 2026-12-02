"""Package attribution through the public CLI with and without a publisher."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PackageAttribution(unittest.TestCase):
    def test_publisher_is_opt_in_and_upstream_credits_survive(self):
        for publisher in (None, 'Example Lab'):
            with self.subTest(publisher=publisher), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                source = folder / 'source'
                source.mkdir()
                upstream = b'Example source model authors\n'
                (source / 'README.md').write_bytes(upstream)
                (source / 'LICENSE').write_text('Example license\n')
                (source / 'config.json').write_text('{}')
                cfg = json.loads((ROOT / 'configs/vision.example.json').read_text())
                self.assertNotIn('publisher', cfg)
                cfg.update(model_dir='source', run_dir='run')
                if publisher is not None:
                    cfg['publisher'] = publisher
                config = folder / 'recipe.json'
                config.write_text(json.dumps(cfg))
                package = folder / 'package'
                subprocess.run([
                    sys.executable, str(ROOT / 'coach.py'), 'multimodal', 'package',
                    '--config', str(config), '--output', str(package),
                ], check=True, capture_output=True)
                info = json.loads((package / 'PROVENANCE.json').read_text())
                self.assertEqual(info['publisher'], publisher)
                self.assertEqual(info['base_model'], cfg['model'])
                self.assertEqual(info['revision'], cfg['revision'])
                self.assertEqual((package / 'UPSTREAM_README.md').read_bytes(), upstream)
                card = (package / 'README.md').read_text()
                notice = (package / 'NOTICE').read_text()
                if publisher:
                    self.assertIn(f'Prepared by {publisher}.', card)
                    self.assertIn(f'Packaged by {publisher} using', notice)
                else:
                    self.assertNotIn('Prepared by ', card)
                    self.assertNotIn('Packaged by ', notice)
                manifest = json.loads((package / 'FILES.json').read_text())
                for name, metadata in manifest.items():
                    data = (package / name).read_bytes()
                    self.assertEqual(metadata['sha256'], hashlib.sha256(data).hexdigest())
                    self.assertEqual(metadata['bytes'], len(data))

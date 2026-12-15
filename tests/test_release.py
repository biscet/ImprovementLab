"""Check the release identity without installing any optional dependencies."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_source_version(self):
        version = (ROOT / 'VERSION').read_text().strip()
        self.assertRegex(version, r'^\d+\.\d+\.\d+$')
        manifest = json.loads((ROOT / 'PUBLIC_FILES.json').read_text())
        self.assertEqual(manifest['version'], version)
        self.assertEqual((ROOT / 'NOTICE').read_text().splitlines()[0],
                         f'Model Improvement Lab v{version}')
        cli = subprocess.check_output(
            [sys.executable, '-S', str(ROOT / 'coach.py'), '--version'], text=True
        )
        self.assertEqual(cli.strip(), f'Model Improvement Lab {version}')

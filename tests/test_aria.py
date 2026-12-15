"""Offline tests of the Aria checkpoint conversion using tiny synthetic tensors."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import aria

ROOT = Path(__file__).resolve().parents[1]


class AriaCliTests(unittest.TestCase):
    def command(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-S", str(ROOT / "coach.py"), "music", "aria", *args],
            text=True, capture_output=True,
        )

    def test_help_without_dependencies(self):
        for command in ("export-lite", "verify-lite"):
            result = self.command(command, "--help")
            self.assertEqual(result.returncode, 0)
            self.assertIn("--full-sha256", result.stdout)

    def test_no_paths_on_missing_input_or_bad_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["verify-lite", "--full", tmp, "--lite", tmp]
            for flags, message in [([], "Cannot read"), (["--full-sha256", "xyz"], "64 hexadecimal")]:
                result = self.command(*args, *flags)
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)
                self.assertNotIn(tmp, result.stderr)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy", "safetensors")),
                     "Install requirements-aria.txt")
class AriaLiteTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.full = self.root / "source"
        self.full.mkdir()
        self.dest = self.root / "converted"
        self.args = SimpleNamespace(action="export-lite", full=self.full, full_sha256=None,
                                    output=self.dest, lite=self.dest)
        self.config = {
            "architecture": "arc_o", "model_type": "arc_o", "architectures": ["OboroAria"],
            "model_name": "Oboro Aria 1.1", "repo_id": "oboro-ai/Oboro-Aria-1.1",
            "version": "1.1.0", "edition": "Full", "tensor_count": 605, "parameters": 66048107,
            "embedding_dim": 512, "sampling_rate": 48000, "window_seconds": 10,
            "description_share": 0.5, "language": ["en", "ru"], "license": "cc-by-nc-4.0",
            "automatic_russian": True, "natural_auto": False, "ru_vocabulary_size": 18013,
            "auxiliary_modes": ["melody_voice", "melody_song"], "tempo_hypotheses": 17,
            "passage_width": 10106, "modes": aria.MODES.copy(), "text_config": {},
            "audio_config": {"caption_encoder": "BandRoutes-student", "caption_dim": 512, "dim": 512},
        }
        self.extra = {"precision": "native", "arc_o_format": "1", "ru_terms": '["тест"]',
                      "tokenizer": "{}", "tokenizer_config": "{}", "processor": "{}"}
        self.tensors = {
            "student_share": np.array(0.5, np.float32),
            "student.network": np.eye(2, dtype=np.float16),
            "russian.0.word.weight": np.eye(2, dtype=np.float16),
            "tempo_adaptive.prior": np.array(0.0, np.float32),
            "passage.blend": np.array([0.3, 0.7], np.float32),
        }
        layout = [[key, "F" + str(t.itemsize * 8), list(t.shape)] for key, t in sorted(self.tensors.items())]
        mock_layout = patch.object(aria, "FULL_LAYOUT", hashlib.sha256(aria.compact(layout).encode()).hexdigest())
        mock_layout.start()
        self.addCleanup(mock_layout.stop)
        self.save()

    def save(self):
        from safetensors.numpy import save_file
        metadata = {k: v if isinstance(v, str) else aria.compact(v) for k, v in self.config.items()}
        save_file(self.tensors, self.full / aria.WEIGHTS, metadata={**metadata, **self.extra})
        (self.full / "config.json").write_text(json.dumps(self.config))

    def test_deterministic_export_and_reopen(self):
        self.args.full_sha256 = aria.sha256(self.full / aria.WEIGHTS).upper()
        first = aria.execute(self.args)
        self.assertNotIn(str(self.root), json.dumps(first))
        self.assertEqual(first["verified_tensors"], 3)
        config, meta, tensors = aria.read_checkpoint(self.dest)
        self.assertEqual(config["edition"], "Lite")
        self.assertEqual(config["parameters"], 55451623)
        self.assertEqual(config["audio_config"], {"optional_index": "Oboro-MuQ-SBS", "routes_share": 0.1, "dim": 512})
        self.assertEqual(meta["description_share"], "0.0")
        self.assertEqual(meta["ru_terms"], self.extra["ru_terms"])
        self.assertEqual(set(tensors), {"russian.0.word.weight", "tempo_adaptive.prior", "passage.blend"})
        self.assertEqual(tensors["tempo_adaptive.prior"].shape, ())
        self.args.output = self.root / "repeat"
        self.assertEqual(first, aria.execute(self.args))
        self.args.action = "verify-lite"
        self.assertEqual(first["lite_sha256"], aria.execute(self.args)["lite_sha256"])

    def test_preserve_existing_directory_and_cleanup_failed_verification(self):
        with patch.object(aria, "verify", side_effect=ValueError("test")):
            with self.assertRaises(ValueError):
                aria.execute(self.args)
        self.assertEqual(list(self.root.iterdir()), [self.full])
        self.dest.mkdir()
        with self.assertRaises(FileExistsError):
            aria.execute(self.args)

    def test_bad_full_checksum_or_tensor_layout(self):
        self.args.full_sha256 = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            aria.execute(self.args)
        self.args.full_sha256 = None
        self.tensors.pop("student_share")
        self.save()
        with self.assertRaisesRegex(ValueError, "tensor names"):
            aria.execute(self.args)
        self.assertFalse(self.dest.exists())

    def test_missing_or_conflicting_fields(self):
        for field in ("version", "model_name", "edition", "text_config", "audio_config"):
            with self.subTest(field=field):
                (self.full / "config.json").write_text(json.dumps({k: v for k, v in self.config.items() if k != field}))
                with self.assertRaises(ValueError):
                    aria.execute(self.args)
        self.extra["edition"] = "Lite"
        self.save()
        with self.assertRaisesRegex(ValueError, "disagrees"):
            aria.execute(self.args)

    def test_reject_permuted_modes_and_lite_fields_in_full(self):
        self.config["modes"].reverse()
        self.save()
        with self.assertRaisesRegex(ValueError, "music modes"):
            aria.execute(self.args)
        self.config["modes"].reverse()
        self.config["audio_config"]["optional_index"] = "other"
        self.save()
        with self.assertRaisesRegex(ValueError, "description branch"):
            aria.execute(self.args)
        self.assertFalse(self.dest.exists())

    def test_reject_nonfinite_and_non_native(self):
        self.extra["precision"] = "F16"
        self.save()
        with self.assertRaisesRegex(ValueError, "native"):
            aria.execute(self.args)
        self.extra["precision"] = "native"
        self.tensors["passage.blend"][0] = float("nan")
        self.save()
        with self.assertRaisesRegex(ValueError, "finite"):
            aria.execute(self.args)

    def test_existing_lite_detects_changed_metadata_and_signed_zero(self):
        from safetensors.numpy import save_file
        aria.execute(self.args)
        self.args.action = "verify-lite"
        _, meta, tensors = aria.read_checkpoint(self.dest)
        save_file(tensors, self.dest / aria.WEIGHTS, metadata={**meta, "ru_terms": "[]"})
        with self.assertRaisesRegex(ValueError, "metadata"):
            aria.execute(self.args)
        tensors["tempo_adaptive.prior"] = tensors["tempo_adaptive.prior"].copy()
        tensors["tempo_adaptive.prior"][...] = -0.0
        save_file(tensors, self.dest / aria.WEIGHTS, metadata=meta)
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            aria.execute(self.args)

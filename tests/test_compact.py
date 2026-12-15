"""Offline checks for Routes v2 fine-tuning, split selection and dual-vector search."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import compact_policy as policy
from scripts import compact_train as trainer

ROOT = Path(__file__).resolve().parents[1]


def available(*packages):
    return all(importlib.util.find_spec(m) for m in packages)


class CompactPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = json.loads((ROOT / "configs/compact.example.json").read_text())
        self.cfg["root"] = str(self.root)
        self.path = self.root / "example.local.json"
        self.path.write_text(json.dumps(self.cfg))

    def test_cli_status_with_no_ml_dependencies(self):
        out = self.root / self.cfg["run"]
        out.mkdir(parents=True)
        state = {"phase": "running", "step": 25}
        (out / "status.json").write_text(json.dumps(state))
        status = subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                str(ROOT / "coach.py"),
                "music",
                "compact",
                "status",
                "--config",
                str(self.path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(status.stdout), state)

    @unittest.skipUnless(available("fcntl"), "Needs POSIX file locking")
    def test_protect_existing_results_and_resume_only_with_train(self):
        out = self.root / self.cfg["run"]
        out.mkdir(parents=True)
        (out / "status.json").write_text('{"phase":"trained"}')
        args = SimpleNamespace(action="train", config=self.path, resume=False)
        with self.assertRaises(FileExistsError):
            trainer.execute(args)
        args.resume = True
        with self.assertRaisesRegex(ValueError, "unfinished"):
            trainer.execute(args)
        args.action = "test"
        with self.assertRaisesRegex(ValueError, "resume"):
            trainer.execute(args)
        self.path.write_text(json.dumps({**self.cfg, "run": "../escape"}))
        with self.assertRaisesRegex(ValueError, "subdirectory"):
            trainer.execute(args)

    @unittest.skipUnless(available("fcntl"), "Needs POSIX file locking")
    def test_fork_and_cycle_use_different_rates(self):
        with patch.object(trainer, "train", side_effect=lambda cfg, *_: cfg):
            args = SimpleNamespace(action="train", config=self.path, resume=False)
            initial = trainer.execute(args)
            self.assertEqual(initial["lr_scale"], 1.0)
            self.assertEqual(initial["adaptation"]["mode"], "base")
            cycle = {**self.cfg, "round": 1, "run": "runs/cycle-01"}
            self.path.write_text(json.dumps(cycle))
            self.assertEqual(trainer.execute(args)["lr_scale"], 0.25)
        with self.assertRaisesRegex(ValueError, "cycle-02"):
            trainer.settings({**cycle, "round": 2})
        with self.assertRaisesRegex(ValueError, "budget"):
            trainer.settings({**self.cfg, "seconds": 0})

    def test_adapt_only_on_validation(self):
        cycle = self.root / "cycle-01"
        cycle.mkdir()
        scores = {
            "split": "validation",
            "score": 0.23,
            "step": 0,
            "captions": {"n": 36, "hits5": 8, "mrr": 0.2},
            "tags": {"n": 1244, "hits5": 200},
            "muq_audio_cosine": 0.8,
            "text_with_fixed_muq": {"hits5": 12, "mrr": 0.23},
        }
        for name in ("baseline", "verified"):
            (cycle / f"{name}.json").write_text(json.dumps(scores))
        (cycle / "test.json").write_text("held out")
        event = {
            **scores,
            "step": 20,
            "event": "validation",
            "tags": {"n": 1244, "hits5": 194},
        }
        (cycle / "metrics.jsonl").write_text(json.dumps(event))
        plan = policy.decide(self.root, 2, 0.22)
        self.assertEqual(plan["mode"], "tags")
        self.assertAlmostEqual(sum(plan["params"]["groups"]), 1.0)
        (cycle / "verified.json").write_text(json.dumps({**scores, "split": "test"}))
        with self.assertRaisesRegex(ValueError, "validation"):
            policy.decide(self.root, 2, 0.22)


@unittest.skipUnless(available("torch", "numpy"), "Needs torch and NumPy")
class CompactRetrievalTests(unittest.TestCase):
    def test_negative_mining_excludes_all_known_matches(self):
        import torch

        from scripts.compact_learning import mine

        queries = torch.eye(8)
        cache = torch.cat([queries, queries, torch.zeros((20, 8))])
        positive = queries @ cache.T > 0
        mined = mine(queries, positive, cache)
        self.assertEqual(mined.shape, (14,))
        self.assertFalse(positive[torch.arange(8), mined[:8]].any())
        self.assertFalse(positive[torch.arange(6), mined[8:]].any())
        self.assertTrue((mined[8:] != mined[:6]).all())

    def test_frozen_music_and_trainable_semantics(self):
        import torch

        from scripts.band_routes import RouteAudio
        from scripts.compact_model import Compact

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        text = torch.nn.Module()
        text.encoder = torch.nn.Module()
        text.encoder.layer = torch.nn.ModuleList(
            [torch.nn.Linear(1, 1) for _ in range(3)]
        )
        model = Compact(RouteAudio(), text).eval()
        model.configure()
        mel = torch.randn(1, 1, 1001, 64)
        music, semantics = model.embed_pair(mel)
        self.assertTrue(torch.allclose(music, semantics))
        self.assertFalse(music.requires_grad)
        self.assertTrue(semantics.requires_grad)
        self.assertEqual(music.shape, (1, 512))
        with torch.no_grad():
            model.semantic.readout[-1].bias[0] += 1
            same_music, changed = model.embed_pair(mel)
        self.assertTrue(torch.equal(music, same_music))
        self.assertFalse(torch.allclose(semantics, changed))
        self.assertFalse(any(p.requires_grad for p in model.heads.parameters()))

    @unittest.skipUnless(available("soundfile", "scipy"), "Needs SoundFile and SciPy")
    def test_song_index_uses_semantic_vector_for_text(self):
        import numpy as np
        import torch

        import route_index as route

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                index=root / "index.npz",
                paths=[root],
                weights=root / "model",
                replace=False,
                device="cpu",
                audio=None,
                text="piano",
                top=2,
            )
            for name in ("a.wav", "b.wav"):
                (root / name).write_bytes(name.encode())
            one, two = torch.eye(2, 512).split(1)
            times = (np.array([0.0]), np.array([3.0]))
            with (
                patch.object(route, "waveform", return_value=None),
                patch.object(
                    route,
                    "encode",
                    side_effect=[(one, two, *times), (two, one, *times)],
                ),
            ):
                route.build(args, None, None, "model-a")
            with self.assertRaisesRegex(ValueError, "Weights differ"):
                route.read_index(args.index, "model-b")
            model = SimpleNamespace(embed_text=lambda _: one)

            def tokenize(*args, **kwargs):
                ids = torch.ones((1, 1), dtype=torch.long)
                return SimpleNamespace(input_ids=ids, attention_mask=ids)

            results = route.search(args, model, tokenize, None, "model-a")
            self.assertEqual(results["tracks"][0]["file"], "b.wav")
            self.assertEqual(results["fragments"][0]["file"], "b.wav")
            starts = route.window_starts(route.WINDOW + route.HOP + 2)
            self.assertEqual(starts.tolist(), [0, route.HOP // 2 + 1, route.HOP + 2])

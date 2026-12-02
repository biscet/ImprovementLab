"""Small CPU regression for resumable mixed updates and exported GGUF factors."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import shutil
from unittest.mock import patch
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch
    from gguf import GGUFReader
    from scripts.training.output_head import DOMAINS, Mix, run_round
except ImportError:
    torch = None


class TinyFeatures:
    def __init__(self):
        self.tick = 0

    def capture(self, row, limit, positions, eos, width, rng):
        self.tick += 1
        gen = np.random.default_rng(int(row["id"]))
        return (gen.normal(size=(6, width)).astype(np.float32), gen.integers(0, 32, size=6), True)


@unittest.skipIf(torch is None, "Install the training environment and gguf-py")
class TrainingResumeTest(unittest.TestCase):
    def test_interrupted_round_matches_continuous_training(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        head = torch.randn(32, 16)
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            fixture = root / "train.jsonl"
            with fixture.open("w") as stream:
                for index in range(50):
                    row = {
                        "id": str(index),
                        "domain": DOMAINS[index % len(DOMAINS)],
                        "messages": [
                            {"role": "user", "content": "Q"},
                            {"role": "assistant", "content": "A"},
                        ],
                    }
                    stream.write(json.dumps(row) + "\n")

            def execute(name, number, stop_at=None):
                backend = TinyFeatures()
                args = SimpleNamespace(
                    run=root / name,
                    round=number,
                    seconds=20,
                    tokens_per_example=6,
                    max_tokens=64,
                    rank=4,
                    seed=55,
                    lr=0.005,
                    microbatch=2,
                    checkpoint_seconds=2,
                )
                args.run.mkdir(exist_ok=True)

                def stop():
                    return stop_at is not None and backend.tick >= stop_at

                return run_round(
                    args,
                    head,
                    31,
                    backend,
                    Mix(fixture, 55),
                    {"base_sha256": "fixture"},
                    stop,
                    clock=lambda: float(backend.tick),
                )

            first = execute("continuous", 1)
            with patch(
                "scripts.training.output_head.export_adapter", side_effect=OSError("interrupted")
            ):
                with self.assertRaises(OSError):
                    execute("before-receipt", 1)
            recovered = execute("before-receipt", 1)
            self.assertEqual(recovered["total_steps"], first["total_steps"])
            self.assertEqual(recovered["adapter_sha256"], first["adapter_sha256"])
            with self.assertRaises(SystemExit) as stopped:
                execute("resumed", 1, stop_at=10)
            self.assertEqual(stopped.exception.code, 75)
            resumed = execute("resumed", 1)
            self.assertEqual(first["adapter_sha256"], resumed["adapter_sha256"])
            self.assertEqual(resumed, execute("resumed", 1))
            self.assertEqual(resumed["examples"], {domain: 4 for domain in DOMAINS})
            misplaced = root / "resumed" / "round-002"
            misplaced.mkdir()
            shutil.copyfile(root / "resumed/round-001/state.pt", misplaced / "state.pt")
            with self.assertRaisesRegex(ValueError, "another round"):
                execute("resumed", 2)
            (misplaced / "state.pt").unlink()
            second = execute("resumed", 2)
            self.assertEqual(second["parent_state_sha256"], resumed["state_sha256"])
            self.assertEqual(second["total_steps"], 8)
            self.assertNotEqual(second["adapter_sha256"], resumed["adapter_sha256"])
            exported = GGUFReader(root / "resumed" / "round-002" / "adapter.gguf")
            factors = {t.name: t.data.astype(np.float32) for t in exported.tensors}
            delta = factors["output.weight.lora_b"] @ factors["output.weight.lora_a"]
            self.assertEqual(delta.shape, (32, 16))
            self.assertTrue(np.isfinite(delta).all() and np.any(delta))


if __name__ == "__main__":
    unittest.main()

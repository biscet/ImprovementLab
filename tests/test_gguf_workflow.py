"""Small CPU-only end-to-end checks for model inspection and output-head training."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

try:
    import numpy as np
    import torch
    from gguf import GGUFWriter
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]


def fixture(path, head=1, side=0):
    writer = GGUFWriter(path, "glm5-next")
    writer.add_eos_token_id(31)
    writer.add_tensor("output.weight", np.full((32, 16), head, dtype=np.float32))
    writer.add_tensor("side.weight", np.full((16, 16), side, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@unittest.skipIf(torch is None, "Install the training environment and gguf-py")
class GGUFWorkflow(unittest.TestCase):
    def invoke(self, *args, check=True):
        return subprocess.run(
            [sys.executable, str(ROOT / "coach.py"), *map(str, args)],
            capture_output=True,
            text=True,
            check=check,
            timeout=45,
        )

    def test_merge_manifest_checks_every_tensor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, merged, targets = (root / n for n in ("base.gguf", "merged.gguf", "targets.json"))
            fixture(base)
            fixture(merged, head=2)
            targets.write_text(
                json.dumps(
                    {"output.weight": hashlib.sha256(np.full((32, 16), 2, np.float32)).hexdigest()}
                )
            )
            result = json.loads(self.invoke("verify-gguf-merge", base, merged, targets).stdout)
            self.assertEqual((result["changed_targets"], result["unchanged_non_targets"]), (1, 1))
            fixture(merged, head=2, side=4)
            self.assertNotEqual(
                self.invoke("verify-gguf-merge", base, merged, targets, check=False).returncode, 0
            )

    def test_train_cli_on_local_feature_fixture(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base.gguf"
            fixture(base)
            template = root / "template.jinja"
            template.write_text("fixture\n")
            rows = root / "train.jsonl"
            rows.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "id": key,
                            "domain": key,
                            "messages": [
                                {"role": "user", "content": "Q"},
                                {"role": "assistant", "content": "A"},
                            ],
                        }
                    )
                    for key in ("math", "code", "reasoning", "en", "ru")
                )
            )

            class Features(BaseHTTPRequestHandler):
                def log_message(self, *_):
                    pass

                def reply(self, body):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(body).encode())

                def do_GET(self):
                    if self.path == "/props":
                        self.reply(
                            {
                                "model_path": str(base),
                                "model_alias": "fixture",
                                "chat_template": "fixture",
                            }
                        )
                    elif self.path == "/lora-adapters":
                        self.reply([])
                    else:
                        self.send_error(404)

                def do_POST(self):
                    data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if self.path == "/apply-template":
                        self.reply({"prompt": "Q<think></think>"})
                    elif self.path == "/tokenize":
                        self.reply({"tokens": [1, 2] if data["parse_special"] else [3]})
                    elif self.path == "/embeddings":
                        self.reply([{"embedding": [[0.5] * 16 for _ in data["content"]]}])
                    else:
                        self.send_error(404)

            with ThreadingHTTPServer(("localhost", 0), Features) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    args = (
                        "train-output-head",
                        "--base",
                        base,
                        "--base-sha",
                        hashlib.sha256(base.read_bytes()).hexdigest(),
                        "--template",
                        template,
                        "--model-alias",
                        "fixture",
                        "--run",
                        root / "run",
                        "--round",
                        1,
                        "--seconds",
                        0.01,
                        "--data",
                        rows,
                        "--server",
                        f"http://localhost:{server.server_port}",
                    )
                    self.invoke(*args)
                    receipt = json.loads((root / "run/round-001/training.json").read_text())
                    self.assertGreaterEqual(receipt["round_steps"], 1)
                    self.assertTrue((root / "run/round-001/adapter.gguf").is_file())
                finally:
                    server.shutdown()
                    thread.join()

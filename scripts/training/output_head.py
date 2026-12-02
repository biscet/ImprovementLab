"""One resumable, five-domain supervised round on the exact frozen GLM GGUF."""

from collections import Counter
import json
import ipaddress
import math
from pathlib import Path
import random
import time
from urllib.parse import urlparse
from http.client import HTTPConnection

import numpy as np
import torch
from torch.nn import functional as F
from gguf import GGUFReader, GGUFWriter, Keys
from gguf.quants import dequantize
from scripts.training.head_files import atomic_write, verify, write_json
from scripts.coach_core.files import digest as sha256

DOMAINS = ("reasoning", "math", "code", "ru", "en")


class Mix:
    def __init__(self, path, seed):
        self.by_domain = {key: [] for key in DOMAINS}
        self.seed = seed
        self.orders = {}
        ids = set()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["domain"]
                turns = row["messages"]
                if (
                    key not in self.by_domain
                    or not isinstance(row["id"], str)
                    or row["id"] in ids
                    or row.get("split", "train") != "train"
                    or not turns
                    or turns[-1]["role"] != "assistant"
                    or not isinstance(turns[-1]["content"], str)
                    or not turns[-1]["content"].strip()
                    or not any(msg["role"] == "user" for msg in turns[:-1])
                ):
                    raise ValueError("Invalid training row, domain or duplicate ID")
                ids.add(row["id"])
                self.by_domain[key].append(row)
        if any(not rows for rows in self.by_domain.values()):
            raise ValueError("Training requires at least one record per domain")

    def get(self, domain, cursor):
        rows = self.by_domain[domain]
        epoch, offset = divmod(cursor, len(rows))
        if self.orders.get(domain, (-1,))[0] != epoch:
            order = list(range(len(rows)))
            random.Random(f"{self.seed}:{domain}:{epoch}").shuffle(order)
            self.orders[domain] = (epoch, order)
        return rows[self.orders[domain][1][offset]]


class FeatureServer:
    def __init__(self, url, base, model_alias, template):
        address = urlparse(url)
        try:
            loopback = ipaddress.ip_address(address.hostname or "").is_loopback
        except ValueError:
            loopback = address.hostname == "localhost"
        if (
            address.scheme != "http"
            or not loopback
            or address.username is not None
            or address.query
            or address.fragment
        ):
            raise ValueError("Use the local private feature server on this machine")
        self.address = address
        props = self.request("/props")
        if (
            Path(props["model_path"]).resolve() != base.resolve()
            or props["model_alias"] != model_alias
        ):
            raise ValueError("Feature server and training backbone differ")
        if props["chat_template"] not in (template, template.removesuffix("\n")):
            raise ValueError("Feature server template differs from the verified GLM template")
        if self.request("/lora-adapters"):
            raise ValueError("Feature capture requires the exact unadapted backbone")

    def request(self, route, data=None):
        body = json.dumps(data).encode() if data is not None else None
        # Connect directly to the selected loopback endpoint. Environment proxies
        # and HTTP redirects must not receive training records.
        connection = HTTPConnection(self.address.hostname, self.address.port, timeout=300)
        try:
            connection.request(
                "POST" if body is not None else "GET",
                self.address.path.rstrip("/") + route,
                body,
                {"Content-Type": "application/json"},
            )
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"Feature server returned HTTP {response.status}")
                return json.load(response)
        finally:
            connection.close()

    def capture(self, row, limit, positions, eos, width, rng):
        turns = row["messages"]
        prefix = self.request(
            "/apply-template", {"messages": turns[:-1], "reasoning_effort": "low"}
        )["prompt"]
        if not prefix.endswith("<think></think>"):
            raise ValueError("Unexpected generation boundary in the private GLM chat template")

        def tokenize(text, special):
            return self.request(
                "/tokenize", {"content": text, "add_special": False, "parse_special": special}
            )["tokens"]

        prompt = tokenize(prefix, True)
        if not prompt or len(prompt) >= limit:
            return None
        # User-facing solutions are assistant content. Tokenizing the continuation
        # separately matches generation from the fixed serialized prompt prefix.
        answer = tokenize(turns[-1]["content"], False)
        if not answer:
            raise ValueError("Empty tokenized answer")
        targets = answer + [eos]
        n = min(len(targets), limit - len(prompt) + 1)
        full = n == len(targets)
        input_ids = prompt + answer[: n - 1]
        shapes = self.request("/embeddings", {"content": input_ids})
        hidden = np.asarray(shapes[0]["embedding"], dtype=np.float32)
        if hidden.shape != (len(input_ids), width):
            raise ValueError(
                f"Expected token-wise embeddings {(len(input_ids), width)}, got {hidden.shape}"
            )
        indices = list(range(n))
        if n > positions:
            indices = sorted([0, n - 1] + rng.sample(range(1, n - 1), positions - 2))
        features = hidden[np.asarray(indices) + len(prompt) - 1]
        if not np.isfinite(features).all() or np.any(np.max(np.abs(features), axis=1) == 0):
            raise ValueError("Invalid feature vector from the embedding server")
        return features, np.array([targets[j] for j in indices], dtype=np.int64), full


def load_head(path, device):
    reader = GGUFReader(path)
    if reader.fields["general.architecture"].contents() != "glm5-next":
        raise ValueError("Unsupported model architecture")
    tensor = next(t for t in reader.tensors if t.name == "output.weight")
    if len(tensor.shape) != 2 or min(tensor.shape) < 1:
        raise ValueError("Expected a two-dimensional output weight")
    width, vocab = map(int, tensor.shape)
    head = torch.empty(
        vocab, width, device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32
    )
    for start in range(0, vocab, 256):
        block = dequantize(tensor.data[start : start + 256], tensor.tensor_type)
        head[start : start + len(block)].copy_(torch.from_numpy(np.array(block, copy=True)))
    return head, int(reader.fields[Keys.Tokenizer.EOS_ID].contents())


def fit_step(head, a, b, opt, samples, microbatch):
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for features, targets in samples:
        length = len(targets)
        for offset in range(0, length, microbatch):
            x = torch.as_tensor(features[offset : offset + microbatch], device=head.device)
            y = torch.as_tensor(targets[offset : offset + microbatch], device=head.device)
            base_logits = F.linear(x.to(head.dtype), head).float()
            delta = F.linear(F.linear(x.float(), a), b)
            loss = F.cross_entropy(base_logits + delta, y, reduction="sum") / (
                len(samples) * length
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            total += loss.detach().item()
    torch.nn.utils.clip_grad_norm_([a, b], 1.0, error_if_nonfinite=True)
    opt.step()
    return total


def export_adapter(path, a, b):
    def write(temp):
        writer = GGUFWriter(temp, "glm5-next")
        writer.add_type("adapter")
        writer.add_string(Keys.Adapter.TYPE, "lora")
        writer.add_float32(Keys.Adapter.LORA_ALPHA, float(a.shape[0]))
        writer.add_tensor("output.weight.lora_a", a.detach().to(torch.float16).cpu().numpy())
        writer.add_tensor("output.weight.lora_b", b.detach().to(torch.float16).cpu().numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    atomic_write(path, write)


def run_round(args, head, eos, features, mix, identity, stop, clock=time.monotonic):
    dest = args.run / f"round-{args.round:03d}"
    dest.mkdir(exist_ok=True)
    state_path = dest / "state.pt"
    report_path = dest / "training.json"
    previous = None
    parent_digest = None
    if args.round > 1:
        prev = args.run / f"round-{args.round - 1:03d}"
        receipt = json.loads((prev / "training.json").read_text())
        if receipt["round"] != args.round - 1 or receipt["identity"] != identity:
            raise ValueError("Previous round or training identity differs")
        previous = prev / "state.pt"
        parent_digest = receipt["state_sha256"]
        verify(previous, parent_digest)
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if (
            report["round"] != args.round
            or report["parent_state_sha256"] != parent_digest
            or report["identity"] != identity
            or report["seconds_requested"] != args.seconds
        ):
            raise ValueError("Completed round configuration or ancestry differs")
        verify(dest / "adapter.gguf", report["adapter_sha256"])
        verify(state_path, report["state_sha256"])
        return report
    torch.manual_seed(args.seed)
    vocab, width = head.shape
    a = torch.nn.Parameter(torch.randn(args.rank, width, device=head.device) / math.sqrt(width))
    b = torch.nn.Parameter(torch.zeros(vocab, args.rank, device=head.device))
    optimizer = torch.optim.AdamW([a, b], lr=args.lr, weight_decay=0.01)
    cursors = {k: 0 for k in DOMAINS}
    rng = random.Random(args.seed)
    elapsed = 0.0
    steps, round_steps = 0, 0
    counts, tokens, skipped, truncated = (Counter() for _ in range(4))
    last_loss = None
    source = state_path if state_path.exists() else previous
    if source:
        # state.pt is created locally; weights_only excludes arbitrary object deserialization.
        state = torch.load(source, map_location="cpu", weights_only=True)
        if state["round"] != (args.round if source == state_path else args.round - 1):
            raise ValueError("Checkpoint belongs to another round")
        if source == state_path and state["parent_state_sha256"] != parent_digest:
            raise ValueError("Checkpoint parent differs")
        if state["identity"] != identity:
            raise ValueError(
                "Checkpoint is from a different base, dataset, or optimizer configuration"
            )
        a.data.copy_(state["a"])
        b.data.copy_(state["b"])
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        cursors = state["cursors"]
        steps = state["steps"]
        if source == state_path:
            if state["seconds_requested"] != args.seconds:
                raise ValueError("Cannot change length of a round already in progress")
            elapsed, round_steps, last_loss = state["elapsed"], state["round_steps"], state["loss"]
            for counter, name in zip(
                (counts, tokens, skipped, truncated), ("examples", "tokens", "skipped", "truncated")
            ):
                counter.update(state[name])
        del state
    start = clock()
    last_save = start

    def seconds():
        return elapsed + clock() - start

    def save():
        state = dict(
            round=args.round,
            parent_state_sha256=parent_digest,
            identity=identity,
            a=a.detach().cpu(),
            b=b.detach().cpu(),
            optimizer=optimizer.state_dict(),
            rng=rng.getstate(),
            cursors=cursors,
            steps=steps,
            elapsed=seconds(),
            round_steps=round_steps,
            seconds_requested=args.seconds,
            loss=last_loss,
            examples=dict(counts),
            tokens=dict(tokens),
            skipped=dict(skipped),
            truncated=dict(truncated),
        )
        atomic_write(state_path, lambda p: torch.save(state, p))

    while (round_steps == 0 or seconds() < args.seconds) and not stop():
        samples = []
        for domain in DOMAINS:
            for _ in range(len(mix.by_domain[domain])):
                row = mix.get(domain, cursors[domain])
                cursors[domain] += 1
                item = features.capture(
                    row, args.max_tokens, args.tokens_per_example, eos, width, rng
                )
                if item is not None:
                    break
                skipped[domain] += 1
            else:
                raise ValueError(f"No record fits --max-tokens in {domain}")
            x, y, full = item
            samples.append((x, y))
            counts[domain] += 1
            tokens[domain] += len(y)
            truncated[domain] += int(not full)
        last_loss = fit_step(head, a, b, optimizer, samples, args.microbatch)
        steps += 1
        round_steps += 1
        if clock() - last_save >= args.checkpoint_seconds or round_steps == 1:
            save()
            last_save = clock()
            print(
                json.dumps(
                    {
                        "round": args.round,
                        "step": round_steps,
                        "elapsed": round(seconds()),
                        "loss": last_loss,
                    }
                ),
                flush=True,
            )
    save()
    if stop():
        raise SystemExit(75)
    adapter = dest / "adapter.gguf"
    export_adapter(adapter, a, b)
    report = dict(
        round=args.round,
        parent_state_sha256=parent_digest,
        base_sha256=identity["base_sha256"],
        identity=identity,
        examples=dict(counts),
        target_tokens=dict(tokens),
        prompts_skipped=dict(skipped),
        answers_truncated=dict(truncated),
        round_steps=round_steps,
        total_steps=steps,
        elapsed_seconds=seconds(),
        seconds_requested=args.seconds,
        last_training_loss=last_loss,
        adapter_sha256=sha256(adapter),
        state_sha256=sha256(state_path),
    )
    write_json(report_path, report)
    return report

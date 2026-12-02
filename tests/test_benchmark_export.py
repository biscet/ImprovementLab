"""Public exports are complete, anonymized and faithful to the native timing model."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.benchmarking.quality import output_quality
from scripts.benchmarking.timings import decode_steps
from scripts.commands.benchmark_export import export

ROOT = Path(__file__).resolve().parents[1]


def measurements():
    for profile in ("no_draft", "parent", "candidate"):
        for repeat in (0, 1):
            answer = "Reference." if profile != "candidate" else "word " * 25
            yield dict(
                variant=profile,
                id="private-task",
                repeat=repeat,
                content=answer,
                output_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                timings=dict(
                    cache_n=0,
                    prompt_n=14,
                    prompt_ms=70,
                    predicted_n=5,
                    predicted_ms=100,
                    predicted_per_second=40,
                ),
                wall_seconds=0.2,
            )


class ExportTests(unittest.TestCase):
    def test_cli_export_omits_raw_text_hashes_and_identifiers(self):
        rows = list(measurements())
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "measurements.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            text = subprocess.check_output(
                [sys.executable, str(ROOT / "coach.py"), "benchmark-export", str(source)], text=True
            )
        for secret in ("private-task", "Reference.", "word ", rows[0]["output_sha256"]):
            self.assertNotIn(secret, text)
        public = json.loads(text)
        self.assertEqual(len(public["samples"]), 6)
        sample = next(row for row in public["samples"] if row["profile"] == "candidate")
        self.assertFalse(sample["same_as_control"])
        self.assertFalse(sample["same_as_parent"])
        self.assertTrue(sample["repetition"])
        self.assertEqual(sample["decode_steps"], 4)
        self.assertEqual(sample["output_tokens"], 5)

    def test_rejects_duplicate_partial_and_cached_observations(self):
        rows = list(measurements())
        for invalid in (rows[:-1], [*rows, rows[0]], []):
            with self.assertRaises(ValueError):
                export(invalid)
        rows[0]["timings"]["cache_n"] = 1
        with self.assertRaises(ValueError):
            export(rows)

    def test_reasoning_only_finish_and_repetition_are_distinct(self):
        self.assertEqual(
            output_quality("<think>unfinished"), {"empty_final": True, "repetition": False}
        )
        self.assertTrue(output_quality("answer", "loop " * 25)["repetition"])
        self.assertFalse(output_quality("a b c d")["repetition"])

    def test_two_native_denominators(self):
        timing = {"predicted_n": 5, "predicted_ms": 100, "predicted_per_second": 50}
        self.assertEqual(decode_steps(timing), 5)
        timing["predicted_per_second"] = 40
        self.assertEqual(decode_steps(timing), 4)
        timing["predicted_per_second"] = 45
        with self.assertRaises(ValueError):
            decode_steps(timing)

    def test_cli_errors_do_not_echo_the_local_source(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sensitive-filename"
            result = subprocess.run(
                [sys.executable, str(ROOT / "coach.py"), "benchmark-export", str(path)],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(str(path), result.stderr)
            self.assertEqual(result.stdout, "")

    def test_content_must_agree_with_the_recorded_hash(self):
        rows = list(measurements())
        rows[0]["content"] = "modified"
        with self.assertRaises(ValueError):
            export(rows)

    def test_single_token_without_a_timed_decode_step(self):
        from scripts.benchmarking.summary import summarize

        rows = list(measurements())
        for row in rows:
            row["language"] = "en"
            row["timings"].update(predicted_n=1, predicted_ms=0, predicted_per_second=0)
        stats = summarize([{"prompt_tokens": 14}], rows)
        self.assertIsNone(stats["decode_speedup_vs_parent_percent"])
        self.assertFalse(stats["candidate_eligible_for_manual_review"])

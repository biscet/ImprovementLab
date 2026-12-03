"""Exercise paired native comparisons with synthetic evidence only."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.benchmarking.measurements import measure_variant
from scripts.benchmarking.summary import review, summarize

ROOT = Path(__file__).resolve().parents[1]


def measurements():
    for label in ("no_draft", "parent", "candidate"):
        for repeat in (0, 1):
            duration = 100 if label == "candidate" else 200
            timings = dict(
                cache_n=0, prompt_n=14, prompt_ms=70, predicted_n=4,
                predicted_ms=duration, predicted_per_second=3000 / duration,
            )
            if label != "no_draft":
                timings.update(draft_n=(2, 6)[repeat], draft_n_accepted=2)
            yield dict(
                id="synthetic-case", variant=label, repeat=repeat,
                content="Synthetic output", language="en",
                prompt_sha256=hashlib.sha256(b"Synthetic input").hexdigest(),
                output_sha256=hashlib.sha256(b"Synthetic output").hexdigest(),
                output_token_ids=[123456, 2, 3, 4],
                timings=timings, wall_seconds=0.3,
            )


class ReviewTests(unittest.TestCase):
    def test_matching_drafts_and_weighted_acceptance(self):
        result = summarize([{"prompt_tokens": 14}], measurements())
        self.assertEqual(result["decode_speedup_vs_parent_percent"], 100)
        self.assertTrue(result["candidate_eligible_for_manual_review"])
        self.assertFalse(result["candidate_installed"])
        counts = result["variants"]["candidate"]["draft"]
        self.assertEqual((counts["accepted"], counts["proposed"]), (4, 8))
        self.assertEqual(counts["acceptance_rate"], 0.5)

    def test_both_drafts_can_agree_and_differ_from_control(self):
        records = list(measurements())
        for row in records[2:]:
            row["output_token_ids"][2] = 7
        result = review(records)
        self.assertEqual(result["candidate_vs"]["parent"]["same_tokens"], 2)
        control = result["candidate_vs"]["no_draft"]
        self.assertEqual(control["same_text"], 2)
        self.assertEqual(control["same_tokens"], 0)
        self.assertEqual(control["earliest_difference_1based"], 3)
        self.assertTrue(result["review_checks"]["decode_at_least_as_fast_as_parent"])
        self.assertFalse(result["candidate_eligible_for_manual_review"])

    def test_aligned_drift_between_repeats(self):
        records = list(measurements())
        for row in records[1::2]:
            row["output_token_ids"][0] = 7
        result = review(records)
        self.assertEqual(result["candidate_vs"]["no_draft"]["same_tokens"], 2)
        self.assertFalse(result["review_checks"]["greedy_token_agreement"])

    def test_shorter_prefix_and_changed_input_suppress_speedup(self):
        records = list(measurements())
        row = records[-1]
        row["output_token_ids"].pop()
        row["timings"].update(predicted_n=3, predicted_per_second=20)
        result = review(records)
        self.assertEqual(result["candidate_vs"]["parent"]["earliest_difference_1based"], 4)
        self.assertIsNone(result["decode_speedup_vs_parent_percent"])
        records = list(measurements())
        records[0]["prompt_sha256"] = "a" * 64
        self.assertIsNone(review(records)["decode_speedup_vs_parent_percent"])

    def test_legacy_and_missing_draft_counters(self):
        records = list(measurements())
        for row in records:
            del row["prompt_sha256"], row["output_token_ids"]
            row["timings"].pop("draft_n", None)
            row["timings"].pop("draft_n_accepted", None)
        result = review(records)
        self.assertFalse(result["candidate_eligible_for_manual_review"])
        self.assertEqual(result["candidate_vs"]["parent"]["token_pairs_checked"], 0)
        self.assertIsNone(result["variants"]["candidate"]["draft"]["acceptance_rate"])

    def test_invalid_evidence(self):
        for ids in ([1, 2, False, 4], [1, 2, -1, 4], [1, 2]):
            records = list(measurements())
            records[-1]["output_token_ids"] = ids
            with self.assertRaises(ValueError):
                review(records)
        for proposed, accepted in ((3, 4), (1, True), (-1, 0), (None, 2)):
            records = list(measurements())
            records[-1]["timings"].update(draft_n=proposed, draft_n_accepted=accepted)
            with self.assertRaises(ValueError):
                review(records)
        records = list(measurements())
        records[0]["timings"].update(draft_n=1, draft_n_accepted=0)
        with self.assertRaises(ValueError):
            review(records)

    def test_missing_proposals_and_repetition_block_eligibility(self):
        records = list(measurements())
        records[-1]["timings"].update(draft_n=0, draft_n_accepted=0)
        records[-1]["output_quality"] = {"empty_final": False, "repetition": True}
        checks = review(records)["review_checks"]
        self.assertFalse(checks["both_drafts_active"])
        self.assertFalse(checks["no_empty_or_repetitive_answers"])

    def test_neither_export_discloses_evidence(self):
        records = list(measurements())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "synthetic.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in records))
            for flags in ([], ["--review"]):
                text = subprocess.check_output(
                    [sys.executable, str(ROOT / "coach.py"), "benchmark-export", *flags, str(path)],
                    text=True,
                )
                for key in ("id", "content", "prompt_sha256", "output_sha256"):
                    self.assertNotIn(records[0][key], text)
                self.assertNotIn("123456", text)
                self.assertNotIn(str(path), text)
                self.assertNotIn("output_token_ids", text)

    def test_collects_native_ids_and_checks_prompt_length(self):
        class Server:
            def api(self, endpoint, payload):
                if payload["n_predict"] == 32:
                    return {}
                if not payload.get("return_tokens"):
                    raise AssertionError("Missing token ID request")
                return {"tokens": [10], "content": "x", "timings": {"prompt_n": 1, "cache_n": 0}}

        row = dict(id="case", prompt="a", prompt_tokens=1, language="en", length_bucket="short")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evidence"
            result = measure_variant(Server(), "parent", [row], path)
            self.assertEqual(len(result), 2)
            self.assertEqual(result[0]["output_token_ids"], [10])
            self.assertEqual(result[0]["prompt_sha256"], hashlib.sha256(b"a").hexdigest())
            row["prompt_tokens"] = 2
            with self.assertRaises(ValueError):
                measure_variant(Server(), "parent", [row], path)

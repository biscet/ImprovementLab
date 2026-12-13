# Draft evaluation and GLM output heads

[Русская версия](llm-experiments.ru.md) · [Project overview](../README.md)

Run commands from the repository root. Set `RUN_DIR` to the local directory of
the experiment you want to review. See the [DFlash2 guide](guide.en.md) for
training and benchmark setup.

## Evaluate a draft

`coach.py benchmark` runs the same held-out prompts twice without a draft,
with the parent draft and with the candidate. Both drafts use the configured
`--spec-type` and device placement. The checks follow the
[ThunderLLM experiments](https://github.com/biscet/LM-Docs/blob/main/docs/runtime/thunderllm.md).
Recompute the aggregate review offline with Python alone.

```bash
python3 coach.py benchmark-export --review "$RUN_DIR/evidence/benchmark-measurements.jsonl"
```

- `candidate_vs` compares generated token IDs and text with both references.
  `earliest_difference_1based` is the earliest differing position across pairs.
  Check `token_pairs_checked` for missing observations.
- `variants` reports agreement between repeats and draft tokens accepted divided
  by tokens proposed across requests with counters.
- `review_checks` requires matching prompts, cache and token counts, timed steps,
  identical tokens and text across all runs, active drafts in every draft request,
  no flagged empty or repetitive answers and decode speed at least equal to the parent.

Older runs may lack evidence for these checks. A pass only qualifies the
candidate for manual review on the measured inputs. It does not establish
task accuracy or install a model.

## Share benchmark measurements

```bash
python3 coach.py benchmark-export "$RUN_DIR/evidence/benchmark-measurements.jsonl" > ../portable.json
oborolabs llm-report ../portable.json
```

The first command works offline with completed no-draft, parent and candidate runs.
It checks both repeats for every case and derives the number of timed decode steps
from the server's native rate. The export contains ordinal case numbers, numeric
timings, text agreement flags and visible-answer quality flags. The latter
count empty final answers and repetitive output, including repetition in reasoning
when the runtime supplies it. Read the resulting JSON directly or use the
`llm-report` command from OboroLabs. Keep the source JSONL private. Both export
modes omit text, token IDs, digests, original case identifiers and host metadata.

## GLM

The output-head recipe learns two low-rank factors for `output.weight` while the
GLM-5 Next backbone stays frozen. It reads a local GGUF, verifies its SHA-256,
and checks the feature server's model path, alias, chat template and adapter list.
Start a compatible ThunderLLM or llama-server locally with the same absolute model
path, `--embeddings --pooling none`, and the selected chat template. The template's
low-reasoning generation boundary must end in `<think></think>`. Install the
[training dependencies](guide.en.md#3-install-the-linux-training-environment)
and the runtime's matching gguf-py package. Allocate sufficient batch,
microbatch and context capacity for the requested token limit.

```bash
python3 coach.py train-output-head --base "$BASE_GGUF" --base-sha "$BASE_SHA256" \
  --model-alias "$MODEL_ALIAS" --template "$CHAT_TEMPLATE" --server "$FEATURE_URL" \
  --data "$TRAIN_JSONL" --run "$RUN_DIR" --round 1 --seconds 60
```

Training JSONL rows have unique IDs, a domain from `reasoning`, `math`, `code`,
`ru`, or `en`, and chat messages ending with an assistant answer. Each optimizer
step samples one row per domain. The timer covers capture and updates. Repeat the
same round to resume, or advance the round number after completion. The output
contains an adapter GGUF and the optimizer checkpoint. The default device for
training the head is CPU. Score the adapter separately with an adapter-aware runtime.
For a merged model, supply an independently obtained JSON map from target tensor
name to expected merged-byte SHA-256.

```bash
python3 coach.py verify-gguf-merge "$BASE_GGUF" "$MERGED_GGUF" "$TARGET_DIGESTS"
```

The verifier checks the full tensor inventory,
dimensions, target digests, and type and byte equality of every other tensor.

### Router normalization

The CPU router probe builds with the same GGML checkout used by ThunderLLM.
It reports the sum of top-eight expert weights for four synthetic logits, using
both denominator rules. These values measure numerical normalization.

```bash
cmake -S capture -B "$BUILD_DIR" -DLLAMA_CPP_DIR="$RUNTIME_SOURCE"
cmake --build "$BUILD_DIR" --target router-normalization
"$BUILD_DIR/router-normalization"
```

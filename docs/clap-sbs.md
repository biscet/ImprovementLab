# Fine-tune the CLAP audio encoder on SBS

[Русская версия](clap-sbs.ru.md) · [Project overview](../README.md)

Use `coach.py music clap` for `laion/clap-htsat-unfused` and a local
SBS-Music-Training collection. The recipe learns low-rank updates in the last
two audio transformer stages and both audio projection layers. It freezes the
text encoder, the text projection, and all original parameters. The standard
rank of eight adds 141,312 trainable parameters.

## Run

Use a separate Linux environment with Python 3.12 and a CUDA build of PyTorch
2.8. The CLAP recipe pins Transformers 4.57.6. Keep this environment separate
from the generative multimodal recipes. Run commands from the repository root.

```bash
python -m pip install -r requirements-clap.txt
cp configs/clap-sbs.example.json configs/clap-sbs.local.json
```

Set `dataset`, `model_dir`, and `run_dir` in the local copy. Resolve relative paths
from the config directory. Use a private, new run directory. The dataset must
contain `library.jsonl`, `profiles/clap.json`, `profiles/text_pairs.jsonl`,
`profiles/audio_triplets.jsonl`, and the audio referenced by the two supervised
splits. The download command retrieves the pinned public base. Skip that command
if the complete model is already present.

```bash
RECIPE=configs/clap-sbs.local.json
python coach.py multimodal download --config "$RECIPE"
python coach.py music clap prepare --config "$RECIPE" --workers 4
python coach.py music clap verify --config "$RECIPE"
nvidia-smi -L
```

Set `SELECTED_GPU_UUID` to the complete identifier from `nvidia-smi -L`.

```bash
export CUDA_VISIBLE_DEVICES="$SELECTED_GPU_UUID"
python coach.py music clap train --config "$RECIPE" --wait-for-gpu 4608
```

The optional wait checks for the same UUID and sufficient free MiB twice
15 seconds apart before importing the training backend. The threshold is an
admission check. Peak memory depends on batch size and the runtime.
The command stays in the foreground. Use a service manager for unattended runs.

```bash
python coach.py music clap status --config "$RECIPE"
python coach.py music clap train --config "$RECIPE" --resume --wait-for-gpu 4608
```

Use the second command only after a checkpointed run has stopped. A file lock
prevents two writers. Identical settings, model assets, data manifests and
cached features are required. SIGTERM and Ctrl+C request a checkpoint. An
abrupt interruption can lose work since the last checkpoint. The six-hour
example starts the clock after feature preparation, GPU admission, text
encoding and baseline measurement. The budget includes periodic validation.
The last step, validation and export may finish after the deadline. The run
also stops at `max_steps` if reached earlier.

## Data and validation

Preparation checks the pinned model revision and weight hash, verifies each
used audio file against its SHA-256, rejects cross-split records and excludes
test clips from the feature cache. It converts mono audio to 48 kHz and saves
CLAP log-mel inputs as float16 arrays. The central crop is at most ten seconds.
Training also samples the beginning and end for clips at least twelve seconds
long. Short clips follow CLAP repeat padding. Validation always uses the center.
The optional CPU check verifies base weights and token lengths for all distinct
training and validation captions. It runs both backward passes on a small sample,
checks checkpoint reload and compares merged model outputs in a temporary
directory. It makes no optimizer updates.

Two symmetric audio/text steps alternate with one triplet step. All known
audio-caption matches within the batch share positive probability. The triplet
step samples axes uniformly. Training masks small time and frequency regions
and penalizes drift from the original audio vector.

| Output | Interpretation |
| --- | --- |
| `run_state.json` | Latest progress, cumulative seconds, baseline and best validation scores |
| `metrics.jsonl` | Per-evaluation scores for text queries and individual comparison axes |
| `checkpoint.pt` | Latest low-rank weights, optimizer, random states and best trained weights |
| `candidate/` | Selected updates merged into a local Transformers model with a training summary |

Text hit@5 counts each distinct validation caption once. A hit requires at least
one paired recording in the top five among captioned validation recordings.
Triplet accuracy is the fraction of strictly positive similarity margins per
axis, averaged across axes. The selection score averages these two metrics.
The best trained checkpoint may still underperform the baseline. Compare both
metrics and assess the held-out test set separately before deployment. Review
the terms of all training sources before sharing weights. This workflow does
not publish the model or modify the search index.

## Continue from the best checkpoint for specific types of similarity

A drum recording can match another recording by rhythm and a different one by
kit sound. Some SBS triplets use precisely the opposite rankings for these two
questions. A single cosine score cannot satisfy both rankings for the same
three clips. Focus training keeps the general profile and learns an independent
copy of its LoRA parameters for each requested axis.

Start with a frozen copy of a trusted `checkpoint.pt` from the standard CLAP run.
Record its SHA-256 and the `best_step` reported by Lab. Copy the original local
recipe to `configs/clap-focus.local.json`, choose a **new** `run_dir`, and set the fields below.
Substitute the real digest and step number. All paths are relative to the recipe.

```json
{
  "focus_checkpoint": "../checkpoints/parent.pt",
  "focus_sha256": "<SHA-256 of parent.pt>",
  "focus_step": 1000,
  "focus_axes": {"drum_timbre": 1, "instrument": 3},
  "learning_rate": 0.000025,
  "warmup_steps": 40,
  "max_seconds": 3600,
  "eval_seconds": 120,
  "save_seconds": 60
}
```

Switch to the new recipe before preparing data. Keep this value of `RECIPE`
for the merge and test commands below.

```bash
RECIPE=configs/clap-focus.local.json
python coach.py music clap prepare --config "$RECIPE" --workers 4
python coach.py music clap train --config "$RECIPE" --wait-for-gpu 4608
```

Use the same data, preprocessing, rank and model. The trainer checks the
checkpoint digest, best step, model, and prepared data fingerprint. Before
starting the clock, it measures the selected parent weights on each requested
validation axis and compares the scores with the saved metrics.

The example alternates one drum-timbre update with three instrument updates
for one hour total. Each profile starts with a fresh optimizer. Only training
triplets from the selected axis are sampled. When instrument labels are present,
half the draws on average choose a label uniformly before sampling a comparison.
A frozen copy of the parent limits drift. Validation, automatic saving and
`--resume` share one budget across profiles.

Each profile must beat its own parent score on validation to replace the initial
weights. A best step of zero means that the parent won. The export contains
a complete Transformers model per folder under `candidate/`. Use `general/`
for general and text queries. Choose `drum_timbre/` or `instrument/` explicitly
for the respective audio comparison, using the same profile to encode the query
and gallery. Results for different profiles are separate measurements. The
`profiles.json` and `sha256.json` files record selection and weight hashes.

## Merge and test a stopped focus run

Use the same focus recipe, unchanged source checkpoint, and prepared cache.
Stop the trainer cleanly or wait for export. The commands below use the original
train and validation identities, enforce a file lock, and never update weights.

```bash
python coach.py music clap merge --config "$RECIPE"
python coach.py music clap verify-merged --config "$RECIPE"
python coach.py music clap prepare-test --config "$RECIPE" --workers 4
python coach.py music clap test --config "$RECIPE"
```

The `merged/` directory stores one complete general Transformers checkpoint.
`profiles.safetensors` holds just the replacement matrices for the other modes,
with all LoRA updates already applied. The loader `clap_profiles.py` selects
a mode in place. Encode both sides of each search in the same mode. Switching
back to `general` restores the original merged tensors without accumulating
updates. Use separate model instances for concurrent searches in different modes.

Merge checks the saved best step for each profile against validation history
and checks a synthetic probe across all profiles and a return to general mode.
`verify-merged` replays the validation split and records metric differences in
`validation-replay.json`. `prepare-test` verifies and caches only held-out audio.
The `test` command compares the original checkpoint with the merged general model
and evaluates each specialist only on its named axis. The result appears in
`test-results.json`. A separate macro average uses the requested profile on
specialized axes and general elsewhere. That average requires the caller to
know the search intent. The caption subsets use the same full gallery. Earlier
text may recur with different held-out recordings. All selection precedes testing.

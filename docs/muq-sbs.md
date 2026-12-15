# Train a MuQ text adapter for music search

[Русская версия](muq-sbs.ru.md) · [Project overview](../README.md)

`music muq train` learns a rank-8 residual update to the output of the MuQ-MuLan
text projection. Both original encoders stay frozen. Training uses English
descriptions and an auxiliary tag task that treats all recordings paired with
the same tag as valid matches. Regularization limits changes to the text vectors.
The audio embeddings stay the same.

## Prepare a local environment

Run from the Lab root in a separate Python 3.12 environment. For Linux with
CUDA, install matching PyTorch 2.8.0, torchaudio 2.8.0 and torchvision 0.23.0
CUDA wheels before installing the remaining dependencies. On Apple silicon,
set `export PYTORCH_ENABLE_MPS_FALLBACK=1` before starting Python. Use
`--device mps` for preparation and `--device cpu` for training on that Mac.
The commands below use CUDA.

```bash
python -m pip install -r requirements-muq.txt
SBS=../SBS-Music-Training
BASE=../muq-base
```

Set `SBS` to an authorized local copy of
[SBS-Music-Training](https://huggingface.co/datasets/oboro-ai/SBS-Music-Training/tree/faa55a18bb9a6e6ec786325f43500bb2758563cc).
Keep its original `profiles/` directory and the referenced audio files.
Use these pinned model snapshots. Skip the downloads if the three directories
already exist with the same files. Check each model card and the dataset terms
before using or sharing the weights and recordings.

```bash
hf download OpenMuQ/MuQ-MuLan-large config.json pytorch_model.bin \
  --revision 2e01c796b71dca71b45251384c04cd7b237c9020 --local-dir "$BASE/mulan"
hf download OpenMuQ/MuQ-large-msd-iter config.json model.safetensors \
  --revision 0562a57814f6f8bbd9fdea0a25921a2fce1a841a --local-dir "$BASE/MuQ-large-msd-iter"
hf download FacebookAI/xlm-roberta-base config.json model.safetensors \
  tokenizer.json tokenizer_config.json sentencepiece.bpe.model \
  --revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 --local-dir "$BASE/xlm-roberta-base"
export HF_HUB_OFFLINE=1
```

## Prepare embeddings and train

Preparation verifies the model files, data manifests and selected recordings
by SHA-256. It takes a central ten-second mono window at 24 kHz, repeating
short clips to fill the window. It saves L2-normalized 512-dimensional float32
vectors in a separate NPZ file per split. Keep the banks and run directory
outside Git.

```bash
python coach.py music muq prepare --dataset "$SBS" --model-dir "$BASE" \
  --banks ../muq-banks --split train --device cuda --batch-size 8 --train-limit 768
python coach.py music muq prepare --dataset "$SBS" --model-dir "$BASE" \
  --banks ../muq-banks --split validation --device cuda --batch-size 8
python coach.py music muq train --banks ../muq-banks --run-dir ../muq-run \
  --device cuda --seconds 3600 --accumulation 64
python coach.py music muq status --run-dir ../muq-run
```

The pilot limits only the auxiliary training recordings to 768, selected by
audio hash. It keeps all 125 training descriptions for 101 recordings.
Omit `--train-limit` or set it to zero to use every auxiliary recording.
Use fresh directories when changing the training set.

| Split | English descriptions | Recordings searched |
| --- | ---: | ---: |
| Training | 125 | 869 in the pilot or 9,056 in full |
| Validation | 36 | 1,956 |
| Test | 345 | 2,095 |

To continue a stopped run, repeat the training command with `--resume` and
the same settings and banks. The 3,600-second budget includes time already
spent training. `checkpoint.pt` holds the resume state. `last.npz` holds
the latest adapter. Use `best.npz` for evaluation. If no trained update
beats the original model on validation, `best.npz` can contain the identity
update at step zero.

For the one-hour pilot, each optimizer step averages 64 mini-batches.
Each mini-batch samples 64 captions and 64 tags, then compares them to the
training gallery in the original space and seven random subspaces. The same
coordinate mask is applied to text and audio. The optimizer uses the caption
loss, one quarter of the tag loss and a penalty for changing text embeddings.

Validation ranks checkpoints by Hit@5 and breaks ties by mean reciprocal rank
(MRR). An exact tie keeps the earlier result. The first checks run at steps
10, 100, 500 and 2,000, with periodic checks every three minutes and a final
check. `best-trained.npz` keeps the strongest trained candidate separately,
including when it falls short of the baseline. The test set does not
participate in selection.

## Optional series of ten training cycles

Start from the adapter selected in the previous run. The example gives each
of ten [preset strategies](../scripts/muq_cycles.py) 120 seconds of training,
20 minutes in total. Each cycle starts with the best adapter so far and a
fresh optimizer. A candidate replaces it only if validation Hit@5 improves
or Hit@5 stays equal and MRR improves.

```bash
python coach.py music muq cycles --banks ../muq-banks --run-dir ../muq-cycles \
  --from-adapter ../muq-run/best.npz --device cuda --seconds 120 --seed 42
python coach.py music muq status --run-dir ../muq-cycles
```

To resume an interrupted series, repeat the first command with `--resume`
and the same settings, banks and starting adapter.
Each cycle has its own directory from `cycle-01` to `cycle-10`. The series
directory holds `status.json`, `summary.json` and the selected `best.npz`.
If `best_cycle` is zero, the starting adapter won.
Use `../muq-cycles/best.npz` in both commands below that take `--adapter`.

Repeated selection on only 36 validation queries can overfit that sample.
Run the test only after all ten cycles and the final selection. Never use
test scores to choose a cycle, strategy or checkpoint.

## Fit a fixed preset on cached vectors

Run one CPU fit in a new directory. Only the training bank contributes to
the weights. The run writes `best.npz` and `status.json`. Both files use the
same format as the iterative trainer's adapter and aggregate status.

```bash
python coach.py music muq calibrate --banks ../muq-banks \
  --preset ridge16 --run-dir ../muq-ridge16
```

| Preset | Rank | Fitting method |
|---|---:|---|
| `ridge4` | 5 | Ridge regression with four singular directions and one correction for the audio and text mismatch |
| `ridge16` | 17 | The same method with 16 singular directions and a larger ridge penalty |
| `broad` | 1 | A shared correction fitted against tagged distractors with a penalty for changing tag queries |
| `narrow8` | 8 | A correction fitted against the nearest five tagged recordings plus seven centered directions |

The alignment presets require disjoint tagged and captioned recordings.
Compare `validation` on the full gallery and `validation_captioned` on just the
recordings that have a caption. A gain in the first case alone may reflect
a preference for one recording source. Lock a single candidate before the
held-out comparison. Use its path in the test and merge commands below.

## Combine two adapters

Use `--share` for the fraction of the second residual applied before normalization.
The following example retains 75% of the first correction and adds 25% of the
second. Both inputs must come from the same training and validation banks.
The combined rank is the sum of both ranks. The status records the input
hashes and the exported step refers to the first checkpoint.

```bash
python coach.py music muq calibrate --banks ../muq-banks \
  --preset narrow8 --run-dir ../muq-narrow8
python coach.py music muq blend --banks ../muq-banks \
  --first ../muq-run/best.npz --second ../muq-narrow8/best.npz \
  --share 0.25 --run-dir ../muq-blend
```

## Refine a caption adapter using tag queries

The optional CPU command learns a residual update from training tags and their
matching recordings. Each tag distributes positive weight evenly over its
distinct matches. A ridge penalty limits movement of caption embeddings.
The solver retains up to 12 additional directions and applies one quarter
of the learned correction. The two sets of training recordings must be
disjoint. The input adapter must match both development banks.

```bash
python coach.py music muq refine-tags --banks ../muq-banks \
  --from-adapter ../muq-blend/best.npz --run-dir ../muq-tags
```

Use the new `best.npz` directly on the base model. It includes the original
adapter. The tag metrics in `status.json` describe the training examples.
Use separate tag queries to estimate generalization. The validation scores
refer to free descriptions.

## Compare with the base model and merge

After validation has selected the adapter, prepare the held-out bank.
Install [OboroLabs](https://github.com/OboroAI/OboroLabs) with its `music`
extra from a checkout that includes `muq-test`. The comparison uses the same
test vectors for the base model and the adapter.

```bash
python coach.py music muq prepare --dataset "$SBS" --model-dir "$BASE" \
  --banks ../muq-banks --split test --device cuda --batch-size 8
oborolabs muq-test ../muq-banks/test.npz --adapter ../muq-run/best.npz
```

**Compare scores only on the same split and gallery.** The
[caption adaptation split](https://huggingface.co/datasets/oboro-ai/SBS-Music-Training/blob/faa55a18bb9a6e6ec786325f43500bb2758563cc/profiles/caption_adaptation/validation.json)
reassigns 125 of the original 506 descriptions to training and 36 to
validation. Its 345-query test scores cannot be compared directly with
the earlier 506-query CLAP results.

Use a new output directory to merge the selected adapter. The export contains
`config.json`, `pytorch_model.bin` and `merge.json`. Keep the audio and text
encoder directories alongside the original model for offline loading.

```bash
python coach.py music muq merge --model-dir "$BASE" \
  --adapter ../muq-run/best.npz --output ../muq-merged
```

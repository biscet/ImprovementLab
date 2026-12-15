# Compact music retrieval with Routes v2

[Русская версия](compact.ru.md) · [Example configuration](../configs/compact.example.json)

Each track and passage has two normalized 512-dimensional vectors. The first
matches reference audio across 13 modes, including melody and instrumentation.
The second matches text. Routes v2 shares the first two temporal blocks, then
gives text retrieval its own audio layers and pooling. Training freezes the
music branch and its similarity heads. It updates the semantic branch, the last
two MiniLM layers and the text projection.

## Search with a local export

Install the dependencies in a dedicated Python environment. Indexing and search
default to CPU. They require a Routes v2 FP16 export with embedded tokenizer and
processor. Training data and teacher banks are unnecessary for search.

```bash
python3 -m pip install -r requirements-compact.txt
W=../compact/runs/base/Oboro-SBS-Routes-v2-F16.safetensors
I=../compact/music.npz
python3 route_index.py index --weights "$W" --index "$I" ../music
python3 route_index.py search --weights "$W" --index "$I" --text "acoustic guitar"
python3 route_index.py search --weights "$W" --index "$I" --audio ../clip.wav --mode melody
python3 route_index.py search --weights "$W" --index "$I" --audio ../clip.wav --start 15 --duration 8 --text "soft drums" --text-weight 0.4
```

The index stores relative paths, file hashes, time ranges and vectors. Keep it
private. Search returns ranked `tracks` and `fragments` from overlapping
10-second windows. Identical audio files are excluded by hash unless you pass
`--include-self`. A mixed query combines audio and text cosine scores. Rebuild
the index with `--replace` after changing weights or upgrading from v1.

## Prepare a training run

This is a recipe for a prepared SBS collection on Linux with one visible CUDA
GPU. It requires external weights and precomputed features. The repository
does not include them or build them from raw audio. The loader checks the SBS
split sizes of 10,027 training, 2,154 validation and 2,413 test recordings.

Copy `configs/compact.example.json` to `configs/compact.local.json`. Paths
resolve from the working directory. Only `run` is relative to `root`. Use a new
directory for each run. Keep local settings and all generated files private.

| Input | Required contents |
| --- | --- |
| `dataset/profiles` | SBS `items.jsonl`, `audio_triplets.jsonl`, `text_pairs.jsonl` and `caption_adaptation/text_pairs.jsonl`. |
| `mel_dirs` | CLAP mel arrays named `<audio SHA-256>.npy` with shape `(1 or 3, 1, 1001, 64)`. The first crop is centered. Include alternate views for training. |
| `root/muq/teacher.npz` | Unique `ids` and corresponding 512-dimensional `audio` vectors for all splits. |
| `root/text/data.json` | 6,347 training `rows` with `text`, `kind`, matching `ids` and `group` for tags. The `eval` mapping holds validation and test lists of `id` and `text` in caption order. |
| `root/text/muq_text.npz` | MuQ `general` and `tags` vectors aligned to the original training rows. |
| `bank` | Parent NPZ with `ids` and `audio` ordered by sorted training IDs followed by sorted validation IDs, plus `text` for the original training rows. Use float32 vectors of width 512. |
| `extra`, `extra_emb` | Expanded training queries in JSON with `text`, `ids` and `source`, plus aligned normalized `general` vectors in NPZ. The recipe expects 18 `human_unverified` rows, 220 combined `train_human_caption_excerpt` and `jamendo_synthetic` rows and additional `synthetic_*` rows. |
| `init` | A Routes v1 FP16 export for round 0, or a Routes v2 FP16 export for later rounds. |

Calculate SHA-256 for `init`, `bank`, `extra` and `extra_emb` and enter those
values in the four corresponding `*_sha256` fields. Run without Python's
optimization flag so that all dataset checks stay enabled.

```bash
C=configs/compact.local.json
python3 coach.py music compact train --config "$C"
python3 coach.py music compact status --config "$C"
```

Set `smoke` to `true` for a 12-update checkpoint and export check. Use a
fresh directory and `smoke: false` for the full run. Each budget covers up to
3,600 seconds of updates and validation. Add `--resume` to the training
command to restore `latest.pt` after interruption. The original deadline
still applies.

## Choose a checkpoint and test it

Round 0 copies the v1 audio tail to initialize the semantic branch, then
selects the highest validation score among trained checkpoints. For further
training, point `init` and its digest at the selected v2 export. Use
`round` 1 with `run` set to `runs/cycle-01`, then 2 with `runs/cycle-02`
and so on. Run each cycle explicitly with the selected parent. Starting
with cycle 2, the policy uses previous validation outcomes to tune the next
cycle. A new export must improve the score without losing caption or tag
Hit@5 against the parent. The trainer reloads the FP16 export and checks
that the frozen branch stayed unchanged.

After selection, run the held-out evaluation once on the final configuration.

```bash
python3 coach.py music compact test --config "$C"
```

The resulting `test.json` reports caption ranks, tag Hit@5 and audio triplet
accuracy by criterion. The policy reads validation results only.

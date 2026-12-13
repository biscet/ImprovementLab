# Train a music retrieval head

[Русская версия](music-retrieval.ru.md) · [Project overview](../README.md)

Use `music train` to fit similarity weights on frozen embeddings. To update the
audio encoder itself, follow the [CLAP guide](clap-sbs.md).

## CPU example

Run the commands from the repository root in a fresh Python environment.

With Python 3.10+ and NumPy, the example creates synthetic embeddings with a
known similarity rule. It fits a head on 24 training triplets and selects among
candidates on eight validation triplets.
Use a new directory for the example and a new filename for the head.

```bash
python3 -m pip install -r requirements-music.txt
python3 examples/music_fixture.py ../music-example
python3 coach.py music train --dataset ../music-example --profile custom \
  --axis melody --output ../melody.json
```

To score the remaining eight test triplets, install
[OboroLabs](https://github.com/OboroAI/OboroLabs) with the `music` extra on Python 3.11+.

```bash
oborolabs music-test ../music-example --profile custom --axis melody --weights ../melody.json
```

## SBS profiles

For the Oboro SBS-Music-Training collection, point `SBS` at the local data
directory containing `items.jsonl`, `triplets.jsonl`, `profiles/` and
`encoder_bank/`. The feature banks and manifests are separate inputs.
The example omits publisher credit. Add `--publisher` only if you want to
include a public credit in the exported JSON.

```bash
python3 coach.py music train --dataset "$SBS" --profile mert --axis genre \
  --output ../mert-genre.json
oborolabs music-test "$SBS" --profile mert --axis genre --weights ../mert-genre.json
```

| SBS profile | Training inputs and output |
| --- | --- |
| `mert`, `mert-mixed`, `clap`, `music-clap` | Core triplets and frozen embeddings. Each run fits nonnegative weights on squared coordinate distances for one axis. |
| `muq` | The Meertens Field extension contains a MuQ bank and labeled melody triplets. Use `--axis melody` with the same dataset root. |
| `hybrid` | Ranked candidate lists from CLAP and MERT. The trainer learns their reciprocal-rank fusion weights for the selected axis. |

Training updates only the retrieval weights. Validation chooses the head or
rank mixture. OboroLabs compares the exported result with its baseline on test.
Head JSONs record source hashes, encoder identity for single-bank profiles, the
selection result and dataset credit. [Training protocol](https://github.com/biscet/LM-Docs/blob/main/docs/music/retrieval-training.md)

## Custom embeddings

For your own embeddings, use the `custom` profile and the layout produced by
the example. Store unique string `ids` and a finite `vectors` matrix in
`encoder_bank/custom.npz`. Each item in `items.jsonl` needs `id` and `split`.
A triplet needs `anchor`, `positive`, `negative`, `axis` and `split`, with three
different IDs from the same split. Use `train`, `validation` and `test`.
For `overall`, include a stable `comparison_id` for each listener judgment.
Set `profile`, `id`, `revision`, `dimension` and optional `dataset_credit` in
`profiles/custom.json`. [Runnable example](../examples/music_fixture.py)

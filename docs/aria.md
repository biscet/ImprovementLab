# Build and verify Oboro Aria 1.1 Lite

[Русская версия](aria.ru.md) · [Project overview](../README.md)

Use Lite for audio similarity, English tags and vocal search. Keep Full for a
native description index. The conversion removes the second audio encoder for
descriptions and its blend coefficient. It keeps the original song, passage,
tempo and text weights. It runs offline on CPU without loading model code.

| Native checkpoint | Parameters | State tensors | Description vectors |
| --- | ---: | ---: | --- |
| Full | 66,048,107 | 605 | Native or optional MuQ |
| Lite | 55,451,623 | 468 | Optional MuQ |

## Prepare the input

Obtain the native root `model.safetensors` and matching `config.json` from
[Oboro Aria 1.1](https://huggingface.co/oboro-ai/Oboro-Aria-1.1) and place them
in `../aria-full`. Use Python 3.10 or later. Run from the Lab repository root.

```bash
python3 -m pip install -r requirements-aria.txt
python3 coach.py music aria export-lite --full ../aria-full --output ../aria-lite
python3 coach.py music aria verify-lite --full ../aria-full --lite ../aria-lite
```

Choose a new directory for the export. To check a separately downloaded
Lite edition, use its directory as `--lite` in the last command.
Both actions accept `--full-sha256` followed by the 64 hexadecimal digits
for the root `model.safetensors` from a trusted copy of `SHA256SUMS`.
The optional check pins the source bytes. The architecture check alone allows
different trained values with the same layout.

## Read the result

The exporter removes `student.*` and `student_share`, updates both configuration
copies and verifies the new files before moving them into place. It rejects
incompatible model versions, non-native precision, nonfinite values, a changed
tensor layout and conflicts between file metadata and configuration.

Both commands report `verified_tensors`, `parameters`, `full_sha256` and
`lite_sha256` in JSON. Expect 468 verified tensors. Different writers can
serialize metadata in different orders, giving different file checksums.
Verification checks the configuration, metadata and every retained tensor's
name, shape, dtype and bytes. It does not measure retrieval quality.

The export contains only `config.json` and `model.safetensors`. It carries
metadata from Full. Keep custom inputs and exports private until you have
reviewed their metadata and the upstream license, notices and credits.
This project ships the conversion tools only.

## Use the weights

Use the [Aria 1.1 runtime and instructions](https://huggingface.co/oboro-ai/Oboro-Aria-1.1/blob/main/USAGE.md).
Point that runtime's `route_index.py` at the new weights. The Lab copy of
`route_index.py` serves [Routes v2](compact.md). Rebuild the index whenever the
weight file changes because the runtime checks its fingerprint.

- Keep `voice.npz` and `voice_cosine.safetensors` with the Aria runtime.
  Build with `--with-song` for `melody_voice` and `melody_song`.
- With Lite, build an optional MuQ description index for Russian requests
  and explicit English `natural` search. Full supplies its own description vectors.

To compare retrieval quality, generate predictions separately for each checkpoint
with the Aria runtime. Follow the [OboroLabs SBS guide](https://github.com/OboroAI/OboroLabs/blob/v1.1.0/docs/en/music.md#sbs-music-benchmark)
to score the predictions offline.

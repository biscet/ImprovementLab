![Model Improvement Lab](assets/model-improvement-lab.svg)

[Русская версия](README.ru.md)

Model Improvement Lab is a command-line toolkit for fine-tuning audio, speech and vision
models, training language model drafts and comparing them with a baseline.
For music search, you can fine-tune CLAP, adapt the text encoder in MuQ,
or index songs and passages with Routes v2. You can also build and verify
Oboro Aria 1.1 Lite from a local Full checkpoint.

## What's new in [v3.2.0](https://github.com/biscet/ImprovementLab/releases/tag/v3.2.0)

| Task | What changed |
| --- | --- |
| [Oboro Aria 1.1 Lite](docs/aria.md) | Build Lite from local Full weights on CPU. Repeated conversions of the same input produce identical weight files. |
| [Checkpoint verification](docs/aria.md) | Compare configuration, metadata and all 468 retained tensors against Full. Optionally pin the input file by SHA-256. |

## Try it offline

From the repository root, run these commands with Python 3.10 or later.
The demo needs no GPU, extra packages or API key.

```bash
python3 coach.py demo --run-dir ../model-improvement-lab-demo
python3 coach.py status --run-dir ../model-improvement-lab-demo
```

The demo simulates a run with synthetic data. It skips training and network calls.
Choose a new directory each time.

## Choose a guide

| Task | Command after `python3 coach.py` |
| --- | --- |
| [Export Oboro Aria 1.1 Lite from Full and verify the weights](docs/aria.md) | `music aria` |
| [Fine-tune CLAP on SBS, merge profiles and test retrieval](docs/clap-sbs.md) · [Config](configs/clap-sbs.example.json) | `music clap` |
| [Train a MuQ text adapter for music search by description](docs/muq-sbs.md) | `music muq` |
| [Fine-tune Routes v2 and index a local music library](docs/compact.md) · [Config](configs/compact.example.json) | `music compact` |
| [Learn music similarity weights or combine CLAP and MERT rankings](docs/music-retrieval.en.md) | `music train` |
| [Adapt vision, speech and audio models](docs/multimodal.md) | `multimodal` |
| [Train a DFlash2 draft with uniform or D-PACE loss](docs/guide.en.md) | `run` |
| [Capture features and train an EAGLE-3 draft](docs/eagle3.en.md) | `eagle3` |
| [Compare tokens, draft acceptance and speed](docs/llm-experiments.en.md) | `benchmark`, `benchmark-export` |
| [Train a GLM output head and verify a merged GGUF](docs/llm-experiments.en.md#glm) | `train-output-head`, `verify-gguf-merge` |

## Keep local data private

Use `*.local.json` for machine-specific settings. Keep credentials, datasets, weights
and run logs out of Git. The [DFlash2 example](docs/guide.en.md#9-configure-deepseek)
sends validation summaries and control settings to the DeepSeek API.

```bash
python3 -m unittest discover -s tests -v
python3 coach.py privacy-check
```

[Architecture (RU)](docs/architecture.ru.md) · [Changelog](CHANGELOG.md) · [Releases](docs/releases.md)

[Apache-2.0](LICENSE) for Lab utilities · [MIT](licenses/DFlash-MIT.txt) for DFlash · [Notices](NOTICE)

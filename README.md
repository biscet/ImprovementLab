![Model Improvement Lab](assets/model-improvement-lab.svg)

[Русская версия](README.ru.md)

Model Improvement Lab is a command-line toolkit for fine-tuning audio, speech and vision
models, training language model drafts and comparing them with a baseline.
For music search, you can fine-tune CLAP on recordings and captions or learn
similarity weights from existing embeddings.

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
| [Fine-tune CLAP on SBS, merge profiles and test retrieval](docs/clap-sbs.md) · [Config](configs/clap-sbs.example.json) | `music clap` |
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

# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Renamed the project from `slm-training` to `mlx-finance-lora`, and the Python
  package from `slm_training` to `mlx_finance_lora`. The `slm-*` commands keep
  their names. Links now point to `github.com/th3jarvis/mlx-finance-lora`.

## [0.4.0] - 2026-07-11

### Added

- `slm-push` publishes each trained LoRA adapter to the Hugging Face Hub
  (`<user>/<repo_prefix>-<model>`) with a generated model card. Configured via a
  new `publish` config section; `--dry-run` previews without network.

### Changed

- Consolidated all generated run artifacts under `outputs/` (data, adapters,
  results, fused models; gitignored). The published report (charts,
  `comparison.md`, `report.html`) now lives in the tracked `docs/` directory, so
  the repo root holds only source, config, tests and docs.

## [0.3.0] - 2026-07-11

### Changed

- Moved the modules into a proper `src/slm_training/` package with a hatchling
  build backend; the project is now an installable package rather than loose
  top-level scripts.
- Added console entry points: `slm-prepare`, `slm-train`, `slm-evaluate`,
  `slm-compare`, `slm-report`, `slm-fuse`, `slm-generate`. The `run_all.sh` and
  `benchmark.sh` scripts and the docs use them.

## [0.2.2] - 2026-07-11

### Added

- The results report now includes a "Setup" block: dataset source and size
  (train/valid/test counts and the `max_samples` cap), training iters, LoRA
  configuration, perplexity example count, and the number of seeds.

### Fixed

- Stale usage examples in `evaluate.py`, `generate.py` and `fuse.py` docstrings
  (old model name) and a stale `SLM_ONLINE` reference in `scripts/make_ca_bundle.sh`.

## [0.2.1] - 2026-07-11

### Fixed

- Seed aggregation matched the per-seed training-metrics files
  (`<name>_s<seed>_train.json`) alongside the eval results, crashing `compare.py`
  at the end of a benchmark run. It now considers only the eval result files.

### Changed

- Ran the full multi-seed benchmark: the headline results table is now the mean
  and standard deviation across three seeds for all nine models.

## [0.2.0] - 2026-07-11

### Added

- Multi-seed benchmarking: `./benchmark.sh` trains and evaluates every model
  once per seed (`benchmark.seeds` in the config) and `compare.py` reports the
  mean and standard deviation across seeds (`tuned ±std`).
- `--seed` on `train.py` and `evaluate.py` with per-seed adapter and result
  paths, so seed runs are independent.

### Changed

- Data is written as a portable user/assistant conversation (system prompt
  folded into the user turn), so every chat template works, including Mistral.
- Results are loaded through a single aggregation helper that handles both a
  single run and multiple seeds.

## [0.1.0] - 2026-07-11

### Added

- Config-driven LoRA fine-tuning of small language models on Apple MLX.
- Reference run across nine models in seven families: Qwen2.5-1.5B, Qwen3-4B,
  Llama-3.2-1B, SmolLM2-1.7B, DeepSeek-R1-Distill (1.5B and 8B), Phi-4-mini,
  Gemma-3-4B and Mistral-7B (with a lower per-model learning rate).
- Financial instruction data from `gbharti/finance-alpaca` (Hugging Face) by
  default, with a deterministic local generator (concept Q&A plus computed
  numeric problems) as an offline fallback.
- Portable user/assistant data format (system prompt folded into the user turn)
  so every chat template works, including Mistral.
- Online by default; `SLM_OFFLINE=1` runs entirely from the local cache.
- Training, evaluation (completion-only perplexity, throughput, sample answers),
  comparison report and bar-chart dashboard.
- Three-file config split: `models.yaml` (models and tuning),
  `dataset_ranges.yaml` (data-generation bounds), `report.yaml` (chart theme).
- `fuse.py` to merge a LoRA adapter into a standalone model and `generate.py`
  for interactive chat.
- Config validation that fails early with a clear message.
- Full test suite with an enforced 100% line-coverage gate, ruff lint and
  format configuration, pre-commit hooks and GitHub Actions CI.

[0.4.0]: https://github.com/th3jarvis/mlx-finance-lora/releases/tag/v0.4.0
[0.3.0]: https://github.com/th3jarvis/mlx-finance-lora/releases/tag/v0.3.0
[0.2.2]: https://github.com/th3jarvis/mlx-finance-lora/releases/tag/v0.2.2
[0.2.1]: https://github.com/th3jarvis/mlx-finance-lora/releases/tag/v0.2.1
[0.2.0]: https://github.com/th3jarvis/mlx-finance-lora/releases/tag/v0.2.0
[0.1.0]: https://github.com/th3jarvis/mlx-finance-lora/releases/tag/v0.1.0

# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Config-driven LoRA fine-tuning of small language models on Apple MLX. The
  reference run covers Qwen2.5-1.5B, Llama-3.2-1B and SmolLM2-1.7B.
- Financial instruction data from `gbharti/finance-alpaca` (Hugging Face) by
  default, with a deterministic local generator (concept Q&A plus computed
  numeric problems) as an offline fallback.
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

[Unreleased]: https://github.com/bha6kar/slm-training/commits/main

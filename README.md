<div align="center">

<h1>Finance LoRA fine-tuning with MLX</h1>

<p><b>Nine small language models from seven families, fine-tuned with LoRA on financial Q&amp;A on Apple Silicon, three seeds each, with one config-driven pipeline from data to report.</b></p>

<p>
  <a href="#results"><img src="https://img.shields.io/badge/Results-nine%20models-257de0?style=for-the-badge" alt="Results: nine models"></a>
  <a href="https://huggingface.co/bha6kar"><img src="https://img.shields.io/badge/Hugging%20Face-adapters-FFD21E?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face: adapters"></a>
  <a href="docs/report.html"><img src="https://img.shields.io/badge/Report-charts-f47230?style=for-the-badge" alt="Report: charts"></a>
  <a href="docs/experiments.md"><img src="https://img.shields.io/badge/Experiments-notes-6e7781?style=for-the-badge" alt="Experiments: notes"></a>
</p>

<p>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-lint%20and%20test-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="CI: lint and test"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/coverage-100%25-brightgreen?style=flat-square" alt="coverage: 100%"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="python: 3.11+"></a>
  <a href="https://github.com/ml-explore/mlx"><img src="https://img.shields.io/badge/MLX-Apple%20Silicon-000000?style=flat-square&logo=apple&logoColor=white" alt="MLX: Apple Silicon"></a>
  <a href="https://docs.astral.sh/uv/"><img src="https://img.shields.io/badge/deps-uv-DE5FE9?style=flat-square&logo=uv&logoColor=white" alt="deps: uv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-yellow?style=flat-square" alt="licence: MIT"></a>
</p>

</div>

<p align="center"><img src="assets/banner.png" width="100%" alt="mlx-finance-lora banner"></p>

Fine-tune small language models on **financial instruction data** using LoRA on
Apple Silicon with [MLX](https://github.com/ml-explore/mlx). The whole pipeline
is config-driven: data preparation, training, evaluation and a comparison report
across every model in the registry.

The reference benchmark fine-tunes nine small models across seven families
(Qwen2.5 and Qwen3, Llama 3.2, SmolLM2, DeepSeek-R1 distills, Microsoft Phi-4,
Google Gemma 3 and Mistral) on a real financial instruction dataset, **each
across three seeds**, and reports the mean and standard deviation of the results.

- **Nine models, seven families, three seeds each.** Qwen2.5 and Qwen3, Llama 3.2, SmolLM2, DeepSeek-R1 distills, Phi-4, Gemma 3 and Mistral, reported as mean and standard deviation.
- **Perplexity 7.2% to 86.6% lower** on a held-out finance-alpaca split, measured on the answer tokens only.
- **Runs on a laptop.** Every run trains on the Mac's unified-memory GPU; the 1-2B models need about 4 GB.
- **Config-driven.** Adding a model is one entry in `configs/models.yaml`; the comparison table, charts and this README's results update from one command.
- **Adapters published.** All nine adapters, plus a QLoRA precision study, are on Hugging Face.

## Architecture

```mermaid
flowchart LR
    A["finance-alpaca<br>or generated data"]:::data --> B["MLX chat format<br>train / valid / test"]:::data
    B --> C["LoRA per model<br>rank 8, 8 layers<br>three seeds"]:::train
    C --> D["Evaluate<br>base and tuned perplexity<br>throughput, samples"]:::score
    D --> E["Compare<br>table, SVG charts<br>README injection"]:::score
    C --> F["Publish adapters<br>Hugging Face"]:::data
    classDef data fill:#e8f1fd,stroke:#257de0,color:#0b1020
    classDef train fill:#fff1e8,stroke:#f47230,color:#0b1020
    classDef azure fill:#0078d4,stroke:#004e8c,color:#ffffff
    classDef score fill:#e9f8ef,stroke:#2ea043,color:#0b1020
```

<p align="center"><em>One pipeline from data to report, driven by the files in <code>configs/</code>.</em></p>

## Contents

- [Architecture](#architecture)
- [What it does](#what-it-does)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Dataset](#dataset)
- [Adding models](#adding-models)
- [Benchmarking (multiple seeds)](#benchmarking-multiple-seeds)
- [Trained adapters and publishing](#trained-adapters-and-publishing)
- [Experiments](#experiments)
- [Development](#development)
- [How the numbers are measured](#how-the-numbers-are-measured)
- [Online and offline modes](#online-and-offline-modes)
- [Results](#results)
- [Project layout](#project-layout)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [Citation](#citation)
- [Licence](#licence)

## What it does

1. Loads a financial instruction dataset. By default it downloads
   [`gbharti/finance-alpaca`](https://huggingface.co/datasets/gbharti/finance-alpaca)
   from Hugging Face; a locally-generated dataset is available as an offline
   fallback. Both are written in MLX chat format.
2. Attaches LoRA adapters to each configured model and fine-tunes them.
3. Evaluates each model on a held-out test split: completion-only perplexity for
   the base and tuned model, generation throughput, and side-by-side sample
   answers.
4. Aggregates everything into a comparison table and injects it into this
   README.

## Requirements

- Apple Silicon Mac (M-series). MLX uses the unified-memory GPU.
- [uv](https://docs.astral.sh/uv/) for environment and dependency management.
- Python 3.11 or newer (uv provisions one automatically; validated on 3.13).
- Enough free memory for your chosen models (roughly 4 GB for the 1-2B models,
  8-12 GB for the 7-8B ones). Trim the `models:` list for a lighter run.
- A Hugging Face login (`uv run hf auth login`) to download the models and
  dataset on the first run.

Dependencies are declared in `pyproject.toml`. Install them with:

```bash
uv sync
```

Note on pins: `mlx-lm` 0.31.3 declares `transformers>=5`, but its tokenizer
registration uses the 4.x API, so the working combination pins
`transformers==4.57.6`. This is forced with uv's `override-dependencies`, so the
resolve is clean and reproducible.

## Quick start

```bash
./run_all.sh
```

That runs `uv sync` and then the four stages end to end. To run stages
individually:

```bash
uv run slm-prepare             # build outputs/data/{train,valid,test}.jsonl
uv run slm-train    --model all     # or --model qwen2.5-1.5b
uv run slm-evaluate --model all
uv run slm-compare                  # comparison.md, charts + README
uv run slm-report                   # charts + docs/report.html only
```

`compare.py` calls `report.py` for you, so the bar charts and the
`docs/report.html` dashboard are produced as part of the normal run.

Chat with a fine-tuned model:

```bash
uv run slm-generate --model qwen2.5-1.5b --prompt "What is the current ratio?"
uv run slm-generate --model qwen2.5-1.5b            # interactive
uv run slm-generate --model qwen2.5-1.5b --base     # base model, no adapter
```

Merge an adapter into a standalone model:

```bash
uv run slm-fuse --model qwen2.5-1.5b     # writes outputs/fused_models/qwen2.5-1.5b/
```

## Configuration

Everything the pipeline does is driven from config; you never edit code to
change models, hyperparameters, dataset size, generation behaviour, chart theme
or the data-generation bounds. The config is split by concern across three files
in `configs/`:

| File | Concern | Sections |
|------|---------|----------|
| `models.yaml` | models and tuning | `dataset`, `train`, `eval`, `generate`, `models` |
| `dataset_ranges.yaml` | data-generation bounds | numeric ranges for each problem type |
| `report.yaml` | presentation | chart colours, canvas size, fonts |

Sections in `models.yaml`:

| Section | Controls |
|---------|----------|
| `dataset` | source, generated dataset size (`numeric_per_type`), split fractions, `max_samples` cap, and the system prompt |
| `train` | shared LoRA hyperparameters (layers, batch size, iters, learning rate, sequence length, rank/scale/dropout) |
| `eval` | perplexity example cap, number of qualitative samples, and the sampling temperature / repetition penalty used for evaluation |
| `generate` | default temperature, max tokens and repetition penalty for `generate.py` |
| `benchmark` | the seeds used by `./benchmark.sh` for multi-seed variance |
| `models` | the model registry |

Each model can override any `train` key, so per-model tuning stays in the config
too:

```yaml
train:
  num_layers: 8
  batch_size: 4
  iters: 120
  learning_rate: 1.0e-4
  lora: { rank: 8, scale: 20.0, dropout: 0.0 }

models:
  - name: qwen2.5-1.5b
    repo: mlx-community/Qwen2.5-1.5B-Instruct-4bit
    enabled: true
  - name: llama-3.2-1b
    repo: mlx-community/Llama-3.2-1B-Instruct-4bit
    enabled: true
  - name: smollm2-1.7b
    repo: mlx-community/SmolLM2-1.7B-Instruct
    enabled: true
    overrides: { batch_size: 2 }   # per-model overrides
```

**To change models:** edit the `models:` list. Set `enabled: true/false` to
include or exclude a model from a run, or add a new entry with its `repo`. The
default `--model all` trains and evaluates every enabled model.

**To change any parameter:** edit the relevant value under `dataset`, `train`,
`eval` or `generate`. After changing anything that affects training or the
dataset, re-run `./run_all.sh`.

## Dataset

By default the pipeline downloads
[`gbharti/finance-alpaca`](https://huggingface.co/datasets/gbharti/finance-alpaca),
a real financial instruction dataset of about 68k instruction/answer pairs, and
caps it with `dataset.max_samples`. Set `dataset.source: bundled` (or run
`uv run slm-prepare --source bundled`) to use the locally-generated
dataset instead: `finance_dataset.py` produces hand-checked concept definitions
plus numeric problems whose answers are computed, so every target answer is
arithmetically correct. The bundled path needs no network and is fully
deterministic. If an `hf` download fails, the pipeline falls back to it
automatically.

The system prompt is folded into the user turn, so each example is a plain
user/assistant conversation. This keeps the data portable across every chat
template, including models such as Mistral that reject a dedicated system role.

## Adding models

The models here are open `mlx-community` checkpoints, so no gating applies. To
add another model, append an entry to the `models:` list in
`configs/models.yaml` with its `repo` and `enabled: true`, then re-run
`./run_all.sh`. For a gated base model (for example the original
`meta-llama/*`), run `uv run hf auth login` and accept the licence on the model
page first. The dataset uses a portable user/assistant format (no separate
system role), so models with strict chat templates work without special
handling.

## Benchmarking (multiple seeds)

The headline results table is produced by this benchmark: it trains and
evaluates every enabled model once per seed in `benchmark.seeds` (default
`[42, 43, 44]`) and reports the mean and standard deviation across seeds.

```bash
./benchmark.sh
```

It writes per-seed adapters and results, then `compare.py` aggregates them so the
table shows `tuned ±std` with the seed count in the status column. Each
`(model, seed)` run is independent and executed one at a time, so a single
failure is logged and skipped without losing the rest (a summary of
completed/failed runs is printed at the end). Re-running is cheap to extend:
add seeds to `benchmark.seeds`, or raise `train.iters` and `dataset.max_samples`
for a heavier benchmark. Nine models times three seeds is roughly a two-hour run.

## Trained adapters and publishing

The fine-tuned weights are **LoRA adapters** (not full models), written to
`outputs/adapters/<model>/[seed<N>/]adapters.safetensors` (~10 MB each). They are
gitignored: weights do not belong in git. To share them, publish to the Hugging
Face Hub:

```bash
uv run slm-push --dry-run --seed 42   # preview what would be uploaded
uv run slm-push --seed 42             # upload each adapter to <you>/finance-lora-<model>
```

`slm-push` needs a Hugging Face **write** token (`uv run hf auth login`); the
repo prefix and visibility are set in the `publish` config section, and each
upload includes a generated model card. To instead produce a standalone merged
model, `uv run slm-fuse --model <name>` writes it to `outputs/fused_models/`.

## Experiments

Beyond the headline benchmark, [`docs/experiments.md`](docs/experiments.md)
records follow-up studies on qwen3-4b: full data vs a 3k subset, the effect of
`max_seq_length`, and a base-precision comparison (4-bit vs 8-bit vs bf16 for
QLoRA), each with perplexity, timing and size.

## Development

```bash
uv run pytest          # unit tests (data generation, splitting, config, charts)
uv run ruff check .    # lint
uv run ruff format .   # apply formatting
```

The config is validated on load (`slm_common.validate_config`), so a missing or
misspelled key fails immediately with a message naming the offending field
rather than surfacing as an obscure error mid-run.

## How the numbers are measured

- **Perplexity** is computed only over the assistant (completion) tokens of each
  held-out test example, using teacher forcing. Lower is better. It measures how
  confidently the model reproduces the reference answers.
- **Training throughput** and **wall time** are read back from the mlx-lm
  training log.
- **Generation throughput** is measured by timing sample generations.

## Online and offline modes

The pipeline is online by default: it downloads models and the dataset from
Hugging Face. To run entirely from the local cache with no network, set
`SLM_OFFLINE=1` (for example `SLM_OFFLINE=1 ./run_all.sh`).

Behind a corporate TLS-intercepting proxy, two settings make the hub reachable:

- uv is configured with `system-certs = true` in `pyproject.toml` so it trusts
  the operating-system trust store.
- Run `scripts/make_ca_bundle.sh` to export the system keychain roots to
  `mac-ca-bundle.pem`; `slm_common.setup_hf_env()` points Python at it
  automatically when present. Neither is needed on a normal network.

<!-- RESULTS:START -->

## Results

Fine-tuning financial instruction data with LoRA on Apple MLX. Perplexity is measured on held-out test answers (lower is better); a reduction means the tuned model predicts the reference answers more confidently than the base model. Loss and perplexity figures are shown as base value to tuned value.

### Setup

- Dataset: `gbharti/finance-alpaca` (hf), capped at `max_samples` = 3000 → train 2400, valid 300, test 300.
- Training: 120 iters, LoRA rank 8, 8 layers (some models override batch size or learning rate).
- Evaluation: perplexity on up to 60 held-out test examples.
- Seeds: 3 (42, 43, 44).

| Model | Base checkpoint | Status | LoRA | Train time | Base PPL | Tuned PPL | PPL reduction |
|-------|-----------------|--------|------|-----------|----------|-----------|---------------|
| `qwen2.5-1.5b` | mlx-community/Qwen2.5-1.5B-Instruct-4bit | trained (×3 seeds) | rank 8, 8 layers | 106.6s | 6.303 | 5.847 ±0.033 | 7.2 ±0.5% |
| `llama-3.2-1b` | mlx-community/Llama-3.2-1B-Instruct-4bit | trained (×3 seeds) | rank 8, 8 layers | 110.6s | 10.0 | 7.359 ±0.043 | 26.4 ±0.4% |
| `smollm2-1.7b` | mlx-community/SmolLM2-1.7B-Instruct | trained (×3 seeds) | rank 8, 8 layers | 51.3s | 5.821 | 5.072 ±0.005 | 12.9 ±0.1% |
| `deepseek-r1-1.5b` | mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit | trained (×3 seeds) | rank 8, 8 layers | 101.8s | 10.846 | 9.632 ±0.064 | 11.2 ±0.6% |
| `phi-4-mini` | mlx-community/Phi-4-mini-instruct-4bit | trained (×3 seeds) | rank 8, 8 layers | 248.0s | 33.933 | 7.184 ±0.08 | 78.9 ±0.2% |
| `gemma-3-4b` | mlx-community/gemma-3-4b-it-4bit | trained (×3 seeds) | rank 8, 8 layers | 284.8s | 48.52 | 6.487 ±0.047 | 86.6 ±0.1% |
| `qwen3-4b` | mlx-community/Qwen3-4B-4bit | trained (×3 seeds) | rank 8, 8 layers | 262.6s | 30.636 | 5.446 ±0.019 | 82.3 ±0.1% |
| `mistral-7b` | mlx-community/Mistral-7B-Instruct-v0.3-4bit | trained (×3 seeds) | rank 8, 8 layers | 174.1s | 12.078 | 4.648 ±0.017 | 61.5 ±0.1% |
| `deepseek-r1-8b` | mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit | trained (×3 seeds) | rank 8, 8 layers | 183.7s | 11.148 | 7.464 ±0.139 | 33.0 ±1.2% |

### Charts

![Test perplexity: base vs fine-tuned](docs/chart_perplexity.svg)

![Perplexity reduction](docs/chart_reduction.svg)

![Training wall time](docs/chart_traintime.svg)

![Generation throughput](docs/chart_throughput.svg)

An interactive dashboard with the same charts is at [`docs/report.html`](docs/report.html).

### Per-model detail

### `qwen2.5-1.5b` (mlx-community/Qwen2.5-1.5B-Instruct-4bit)

- Base model: mlx-community/Qwen2.5-1.5B-Instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 106.6s wall time, 763.8 tok/s training throughput
- Validation loss: 3.085 to 1.234
- Test perplexity (completion-only): 6.303 to 5.847 (7.2% lower)
- Generation throughput: 96.5 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home for your family can be approached in several ways, depending on the type of financing you need and where it's located. Here are some common methods:

1. **Home Equity Loan**: If your home is already owned, a Home Equity Line of Credit (HELOC) or HELOC can be used to finance the construction. This type of loan uses your home's equity as collateral.

2. **Construction Loans**: These are specifically designed for projects like building a new house or renovating an existing one, and they often include provisions to cover the costs of construction.
- Tuned: I would suggest you to look into the following options for raising finance: 1. Savings - You can put money in a bank account or invest it in stocks, bonds and ETFs to get returns on your savings. 2. Investments - If you have some extra cash that is not needed for immediate spending, you can invest it in stocks or ETFs to get returns on your investment. 3. Renting - You could rent out a room in your home and earn money from it, which can be used to pay off the mortgage or buy other things. 4. Selling items -

### `llama-3.2-1b` (mlx-community/Llama-3.2-1B-Instruct-4bit)

- Base model: mlx-community/Llama-3.2-1B-Instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 110.6s wall time, 734.7 tok/s training throughput
- Validation loss: 3.942 to 1.306
- Test perplexity (completion-only): 10.0 to 7.359 (26.4% lower)
- Generation throughput: 107.3 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: I'd be happy to help you with your question.

Raising finance to build a home for your family can be challenging, but there are several options you can consider:

1. **Personal Loan**: You can apply for a personal loan from a bank or credit union to cover the cost of building your home. This type of loan typically has a fixed interest rate and repayment term.
2. **Home Equity Loan**: If you already own your home, you can consider taking out an equity loan to borrow against the value of your property.
3. **Home Improvement Loan**: Some lenders offer a home improvement
- Tuned: You can raise finance to build a home for your family by using various methods such as saving, applying for loans or credit cards and taking out mortgages. You should also consider setting up an emergency fund to ensure you have enough money in case of any financial emergencies.

### `smollm2-1.7b` (mlx-community/SmolLM2-1.7B-Instruct)

- Base model: mlx-community/SmolLM2-1.7B-Instruct
- Training: 120 iters, batch 2, 8 LoRA layers (rank 8), 51.3s wall time, 882.0 tok/s training throughput
- Validation loss: 3.179 to 1.301
- Test perplexity (completion-only): 5.821 to 5.072 (12.9% lower)
- Generation throughput: 47.2 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: As a financial assistant, I can provide guidance on various aspects of finance and investing. However, raising funds specifically for home construction is more related to real estate or personal finance than general financial advice.

That being said, here are some steps you could consider:

1. **Personal Savings**: Start by saving as much money as possible for the down payment and other construction costs. This can be done through regular savings, selling items you no longer need or use, or by reducing your expenses if possible.

2. **Home Equity Loan**: If you own a home and have built up some
- Tuned: You can raise finance to build a home for your family by using various methods. Here are some options:

1. Personal Savings: You could use the money you have saved over time to build a home for your family. 

2. Home Equity Loan or Line of Credit: If you own a property, you can use the equity in that property to borrow money for your home construction project. 

3. Mortgage Loan: You could take out a mortgage loan from a bank or other financial institution, which would provide you with the funds to build your home. 

4. Crowdfunding: You

### `deepseek-r1-1.5b` (mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit)

- Base model: mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 101.8s wall time, 650.1 tok/s training throughput
- Validation loss: 3.766 to 2.121
- Test perplexity (completion-only): 10.846 to 9.632 (11.2% lower)
- Generation throughput: 118.9 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Okay, so I need to figure out how to raise finance for building a home. Hmm, where do I start? Well, first off, I know that raising money is important because you don't want to build a house without enough funds. But how do you actually get those funds? Let me think about the different ways.

I remember hearing that banks and loans are common methods, but I'm not sure how they work. Maybe you need to have some kind of credit history? Like if my parents bought a house and gave me their loan, that would be good. But I don't know
- Tuned: I'm trying to figure out how I can raise money for a home. My family needs a place, and we're not sure where to start. First off, the goal is probably to buy an apartment or rent out our space for us. I need a way to get that money without taking on too much risk, so maybe raising some savings would be the first step. If we don't have enough income right now, I can look into taking out a loan or using an investment property appraiser to see if the home is worth buying. If it's not too expensive, I can use

### `phi-4-mini` (mlx-community/Phi-4-mini-instruct-4bit)

- Base model: mlx-community/Phi-4-mini-instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 248.0s wall time, 258.9 tok/s training throughput
- Validation loss: 4.215 to 1.685
- Test perplexity (completion-only): 33.933 to 7.184 (78.9% lower)
- Generation throughput: 59.8 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Building a home for your family is an important milestone, but it can be financially challenging as well. There are several ways you could raise finance to achieve this goal:

1) Self-funding:
This is the most direct way but not always feasible depending on personal circumstances and financial situation. It involves setting aside a portion of income to save up for down payments, closing costs etc.

2) Home mortgage:
This is one way you could fund your home purchase through a bank or other lending institutions. This involves borrowing money from an institution and promising to repay it over time with interest.

3) Government grants
- Tuned: You can take several approaches to raise finance for building a home. The most common methods are personal savings, loans and financing options such as the following: 
1) Personal Savings - This is when you save up to buy a home. 2)
Home Equity Loan – If your family already has an equity in their current property, they can take out the equivalent of that value to buy a new home. 3) Bank Loans – The family will need an approved mortgage from their bank or lending institution, which is typically secured by the property itself and backed up with a home equity loan. 4

### `gemma-3-4b` (mlx-community/gemma-3-4b-it-4bit)

- Base model: mlx-community/gemma-3-4b-it-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 284.8s wall time, 245.4 tok/s training throughput
- Validation loss: 6.15 to 1.523
- Test perplexity (completion-only): 48.52 to 6.487 (86.6% lower)
- Generation throughput: 54.9 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Okay, let's break down how you can raise finance to build a home for your family. This is a significant undertaking and requires careful planning and exploring multiple funding options. Here's a detailed breakdown, categorized by approach:

**1. Traditional Financing – Loans:**

* **Construction Loan:** This is the most common route for building a home. Unlike a standard mortgage, a construction loan doesn't finance the *completed* house; it finances the *process* of building it.
    * **How it works:** The lender provides an advance for materials and labor, then releases
- Tuned: Raising finance to build a home is an exciting but complex process. There are many options available, each with its own advantages and disadvantages. It's important to explore them all before making a decision. This is not financial advice - it is an explanation of options, which you should discuss with finance professionals and legal advisors to determine what's best for your situation.

### `qwen3-4b` (mlx-community/Qwen3-4B-4bit)

- Base model: mlx-community/Qwen3-4B-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 262.6s wall time, 274.6 tok/s training throughput
- Validation loss: 4.082 to 1.444
- Test perplexity (completion-only): 30.636 to 5.446 (82.3% lower)
- Generation throughput: 51.0 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: <think>
Okay, the user wants to know how to raise finance for building a home. Let me start by breaking down the possible options.

First, traditional mortgages are probably the most common. They can get a loan from a bank or an institution. Maybe mention different types like fixed-rate vs variable-rate, and maybe FHA loans if they're first-time buyers.

Then there's the option of a home equity loan or line of credit. But that might not be ideal for new construction since you don't have equity yet. Maybe mention it as an alternative if they already have a home.

Savings and
- Tuned: <think>

</think>

I can help you understand how to raise finance for building a home. The best way is to get a mortgage, but there are other options depending on your situation and the type of property you want to build. Here's an overview of how to raise finance for a new home: 
1. Get pre-approved for a mortgage, which will tell you what you can afford and help you get the best interest rate.
2. Save up for at least 10% of your home's value, which will be used to pay for closing costs and other expenses.
3. Get

### `mistral-7b` (mlx-community/Mistral-7B-Instruct-v0.3-4bit)

- Base model: mlx-community/Mistral-7B-Instruct-v0.3-4bit
- Training: 120 iters, batch 2, 8 LoRA layers (rank 8), 174.1s wall time, 228.7 tok/s training throughput
- Validation loss: 3.457 to 1.664
- Test perplexity (completion-only): 12.078 to 4.648 (61.5% lower)
- Generation throughput: 33.8 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home can be achieved through several methods. Here are some common options:

1. Savings: This is the most straightforward method, where you save enough money over time to cover the cost of building your home.

2. Mortgage Loan: A mortgage loan is a type of loan specifically used to buy real estate or as a line of credit secured by real estate. You'll need to have a good credit score and stable income to qualify for a mortgage loan.

3. Home Construction Loan: This is a short-term
- Tuned: 1. Self-funding: You can use your own savings to build a home for your family.
2. Home loans: A mortgage is the most common way of raising finance to build a home. You can apply for a construction loan, which allows you to draw down funds as each stage of the building process is completed.
3. Family loans: You can ask family members for a loan, but make sure to put it in writing and set up repayment terms.
4. Home loans with family guarantee: You can ask a family member to act as a guar

### `deepseek-r1-8b` (mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit)

- Base model: mlx-community/DeepSeek-R1-Distill-Llama-8B-4bit
- Training: 120 iters, batch 2, 8 LoRA layers (rank 8), 183.7s wall time, 189.3 tok/s training throughput
- Validation loss: 3.846 to 2.009
- Test perplexity (completion-only): 11.148 to 7.464 (33.0% lower)
- Generation throughput: 37.0 tok/s

Sample prompt: *You are a precise financial assistant. Answer questions about finance, accounting, markets and investing clearly and correctly.

How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Okay, so I want to build a home for my family. That's a big project! First, I need to figure out how to raise the finance for it. Let me think about where I can get money from.

I know my own savings and investments, but that might not be enough. Maybe I should look into getting a mortgage. But wait, how does that work? Do I go to the bank and show them my income? What documents do they need?

I've heard about down payments. How much should I save up for that? Maybe 20% of the home price is
- Tuned: I want to build a family home, so I need to figure out how to get the money for it. Should I go with traditional mortgage or maybe try some other funding sources? Let me think about my options.

First, I have a good job and stable income. That's probably the best starting point for any kind of loan. Traditional mortgages are an option, but I wonder if there are other ways to get a lower rate or better terms.

I've heard about using my own money. If I have savings, that could be a good start. But how much should I use? Should I

<!-- RESULTS:END -->

## Project layout

```
mlx-finance-lora/
  pyproject.toml          package metadata, dependencies, entry points
  src/mlx_finance_lora/
    finance_dataset.py    builds the financial instruction dataset
    prepare_data.py       writes train/valid/test in MLX chat format
    train.py              LoRA fine-tuning driver (per model)
    evaluate.py           perplexity, throughput, sample generations
    compare.py            builds the comparison report, injects into README
    report.py             renders bar charts (SVG) and docs/report.html
    fuse.py               merge a LoRA adapter into a standalone model
    generate.py           chat with a fine-tuned model
    slm_common.py         shared config / path / environment helpers
  configs/                models.yaml, dataset_ranges.yaml, report.yaml
  tests/                  pytest unit tests
  run_all.sh              end-to-end pipeline (single run per model)
  benchmark.sh            multi-seed benchmark (mean/std across seeds)
  docs/                   published report: charts, comparison.md, report.html (tracked)
  outputs/                generated run artifacts: data, adapters, results, fused_models (gitignored)
```

The scripts are also installed as console commands: `slm-prepare`,
`slm-train`, `slm-evaluate`, `slm-compare`, `slm-report`, `slm-fuse`,
`slm-generate` and `slm-push` (run any of them with `uv run <command>`).

## Limitations

This is a reproducible **demonstration**, not a rigorous leaderboard. Read the
numbers as relative, same-recipe signal rather than an authoritative benchmark.

- **Scale is tuned for speed.** The reference run caps `gbharti/finance-alpaca`
  at `dataset.max_samples: 3000` and trains for `iters: 120`. That is enough to
  show clear per-model movement but is well short of a full fine-tune. For a
  serious comparison, raise `max_samples` (up to the full ~68k) and `iters`,
  which the config supports directly.
- **Perplexity is a proxy, not task accuracy.** Lower completion perplexity means
  the model predicts the reference answers more confidently; it does not measure
  factual correctness. A fuller benchmark would add task-specific metrics (for
  example graded answer accuracy). The table reports mean ± std across three
  seeds; the variance is small, but the ranking still reflects one LoRA recipe.
- **Single configuration.** All models share one LoRA recipe (rank, layers,
  learning rate, apart from Mistral's lower rate). Per-model tuning would change
  the ranking; treat the table as a starting point, not a final verdict.
- **The offline bundled dataset is small and template-heavy** by design. It
  exists for deterministic, network-free runs and is not meant for benchmarking;
  use the Hugging Face source for anything comparative.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and
the checks that must pass (`ruff format`, `ruff check`, `pytest` at 100%
coverage), and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community standards.
Security issues: see [SECURITY.md](SECURITY.md).

## Citation

If this work is useful to you, please cite the repository:

```bibtex
@misc{saikia2026_mlx_finance_lora,
  author       = {Bhaskar Saikia},
  title        = {Finance LoRA fine-tuning with MLX},
  year         = {2026},
  howpublished = {\url{https://github.com/th3jarvis/mlx-finance-lora}}
}
```

## Licence

Released under the [MIT Licence](LICENSE).

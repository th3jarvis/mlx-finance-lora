# slm-training

![CI](https://github.com/bha6kar/slm-training/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen.svg)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

Fine-tune small language models on **financial instruction data** using LoRA on
Apple Silicon with [MLX](https://github.com/ml-explore/mlx). The whole pipeline
is config-driven: data preparation, training, evaluation and a comparison report
across every model in the registry.

The reference run fine-tunes four small models (Qwen2.5-1.5B, Llama-3.2-1B,
SmolLM2-1.7B and DeepSeek-R1-Distill-Qwen-1.5B) on a real financial instruction
dataset and reports measured results for each.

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
- Around 8 GB of free memory for the 1-1.7B models used here.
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
uv run python prepare_data.py             # build data/{train,valid,test}.jsonl
uv run python train.py    --model all     # or --model qwen2.5-1.5b
uv run python evaluate.py --model all
uv run python compare.py                  # comparison.md, charts + README
uv run python report.py                   # charts + results/report.html only
```

`compare.py` calls `report.py` for you, so the bar charts and the
`results/report.html` dashboard are produced as part of the normal run.

Chat with a fine-tuned model:

```bash
uv run python generate.py --model qwen2.5-1.5b --prompt "What is the current ratio?"
uv run python generate.py --model qwen2.5-1.5b            # interactive
uv run python generate.py --model qwen2.5-1.5b --base     # base model, no adapter
```

Merge an adapter into a standalone model:

```bash
uv run python fuse.py --model qwen2.5-1.5b     # writes fused_models/qwen2.5-1.5b/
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
`uv run python prepare_data.py --source bundled`) to use the locally-generated
dataset instead: `finance_dataset.py` produces hand-checked concept definitions
plus numeric problems whose answers are computed, so every target answer is
arithmetically correct. The bundled path needs no network and is fully
deterministic. If an `hf` download fails, the pipeline falls back to it
automatically.

## Adding models

All three models are open `mlx-community` checkpoints, so no gating applies. To
add another model, append an entry to the `models:` list in
`configs/models.yaml` with its `repo` and `enabled: true`, then re-run
`./run_all.sh`. For a gated base model (for example the original
`meta-llama/*`), run `uv run hf auth login` and accept the licence on the model
page first.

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

| Model | Base checkpoint | Status | LoRA | Train time | Base PPL | Tuned PPL | PPL reduction |
|-------|-----------------|--------|------|-----------|----------|-----------|---------------|
| `qwen2.5-1.5b` | mlx-community/Qwen2.5-1.5B-Instruct-4bit | trained | rank 8, 8 layers | 114.2s | 6.8 | 5.946 | 12.6% |
| `llama-3.2-1b` | mlx-community/Llama-3.2-1B-Instruct-4bit | trained | rank 8, 8 layers | 114.7s | 9.81 | 7.425 | 24.3% |
| `smollm2-1.7b` | mlx-community/SmolLM2-1.7B-Instruct | trained | rank 8, 8 layers | 84.5s | 5.732 | 5.018 | 12.4% |
| `deepseek-r1-1.5b` | mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit | trained | rank 8, 8 layers | 112.6s | 11.033 | 10.051 | 8.9% |

### Charts

![Test perplexity: base vs fine-tuned](results/chart_perplexity.svg)

![Perplexity reduction](results/chart_reduction.svg)

![Training wall time](results/chart_traintime.svg)

![Generation throughput](results/chart_throughput.svg)

An interactive dashboard with the same charts is at [`results/report.html`](results/report.html).

### Per-model detail

### `qwen2.5-1.5b` (mlx-community/Qwen2.5-1.5B-Instruct-4bit)

- Base model: mlx-community/Qwen2.5-1.5B-Instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 114.2s wall time, 702.5 tok/s training throughput
- Validation loss: 3.102 to 1.39
- Test perplexity (completion-only): 6.8 to 5.946 (12.6% lower)
- Generation throughput: 84.6 tok/s

Sample prompt: *How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home for your family involves several steps, including planning, budgeting, and securing funding. Here’s an overview of the process:

1. **Define Your Needs**: Determine how much money you need to build your home. This includes land costs, construction materials, labor, permits, and any additional expenses.

2. **Create a Budget**: Develop an accurate budget that covers all aspects of the project from start to finish. Include estimates for each component, including land acquisition costs.

3. **Research Funding Options**: Explore various sources of funding available in your area:
   -
- Tuned: I would recommend that you start by researching the type of home and its location. You can then look into financing options such as a mortgage, which is typically offered to buyers who have good credit scores and down payments. If you don't qualify for a traditional mortgage, there are other options such as FHA loans or VA loans that offer more flexible terms. You can also look into purchasing an existing home and then selling it later, which is a good option if you don't have enough down payment or your credit score isn't high. You can also look into purchasing land and building the home yourself, which

### `llama-3.2-1b` (mlx-community/Llama-3.2-1B-Instruct-4bit)

- Base model: mlx-community/Llama-3.2-1B-Instruct-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 114.7s wall time, 777.1 tok/s training throughput
- Validation loss: 3.874 to 1.312
- Test perplexity (completion-only): 9.81 to 7.425 (24.3% lower)
- Generation throughput: 109.3 tok/s

Sample prompt: *How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home for your family can be challenging, but there are several steps you can take to increase your chances of securing the funds needed:

1. **Create a budget and financial plan**: Start by creating a detailed budget that outlines all your income sources, expenses, debts, and savings goals. This will help you identify areas where you can cut back to free up more money for a home loan.

2. **Check your credit score**: Your credit score plays a significant role in determining whether you'll be approved for a mortgage or not. A good credit score can help you qualify
- Tuned: To raise finance, you should be able to provide a 10% deposit for the purchase of your home. You can also use other options such as saving up or using savings and investments, which are typically used to buy a house.

### `smollm2-1.7b` (mlx-community/SmolLM2-1.7B-Instruct)

- Base model: mlx-community/SmolLM2-1.7B-Instruct
- Training: 120 iters, batch 2, 8 LoRA layers (rank 8), 84.5s wall time, 814.5 tok/s training throughput
- Validation loss: 2.745 to 1.465
- Test perplexity (completion-only): 5.732 to 5.018 (12.4% lower)
- Generation throughput: 48.3 tok/s

Sample prompt: *How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Raising finance to build a home for your family can be challenging, but there are several options you could consider:

1. Personal Savings: The most straightforward way is to use your own savings or emergency fund for the purpose of building a home. This method can be less stressful and you won't have to worry about interest rates, but it may require significant financial sacrifices in the short term.

2. Home Equity Loan: If your home is worth more than what you owe on it, you can use this equity to borrow money for a down payment or other expenses. This method allows you to
- Tuned: You can raise finance to build a home for your family by using various methods. Here are some options:

1. Personal Savings: Start saving money from each paycheck and use it to build a home fund. 

2. Home Equity Loan or Line of Credit: If you have an existing mortgage, you can take out a loan against the equity in your home to use for building. 

3. Home Equity Credit Card: Some credit cards offer cash-back rewards or low interest rates that can be used towards home improvements, including building a new home.

4. Rent to Own:

### `deepseek-r1-1.5b` (mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit)

- Base model: mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit
- Training: 120 iters, batch 4, 8 LoRA layers (rank 8), 112.6s wall time, 680.4 tok/s training throughput
- Validation loss: 3.804 to 2.117
- Test perplexity (completion-only): 11.033 to 10.051 (8.9% lower)
- Generation throughput: 90.6 tok/s

Sample prompt: *How can I raise finance to build a home for my family*

- Reference: As I see it, there are 2 potential solutions - Joining with another person or 2, and buying a house with multiple bedrooms. I am in the US, and I've seen immigrants living in tight accommodations that would seem unacceptable to most of us. But, with the combined incomes, they were able to buy the house and quickly pay for it, and then buy another.  $800/mo is about $5/hr. Below US minimum wage. Use your skills to take on additional work on line. A virtual assistant position can increase your income quite a bit.  Keep in mind, as someone on the other side of the world, my advice may not be practical for you, these are just my thoughts.
- Base: Okay, so I need to figure out how to raise finance for building a home. Hmm, where do I start? Well, first off, I guess the main thing is understanding what exactly I need to build. A home for my family probably means a place where all of us can live together comfortably, right? So maybe it's not just one person building the house; everyone needs to contribute. That makes sense.

Now, raising finance... I think that means getting money from people or businesses who can help build the home. But how do you actually get started? Maybe through loans or grants?
- Tuned: To build a home for my family, I need to raise enough funds. How can I do that?

<!-- RESULTS:END -->

## Project layout

```
slm-training/
  configs/models.yaml     model registry + tuning hyperparameters
  configs/dataset_ranges.yaml  numeric bounds for generated problems
  configs/report.yaml     chart theme (colours, size, fonts)
  finance_dataset.py      builds the financial instruction dataset
  prepare_data.py         writes train/valid/test in MLX chat format
  train.py                LoRA fine-tuning driver (per model)
  evaluate.py             perplexity, throughput, sample generations
  compare.py              builds the comparison report, injects into README
  report.py               renders bar charts (SVG) and results/report.html
  fuse.py                 merge a LoRA adapter into a standalone model
  generate.py             chat with a fine-tuned model
  slm_common.py           shared config / path / environment helpers
  run_all.sh              end-to-end pipeline
  tests/                  pytest unit tests
  data/  adapters/  results/  fused_models/
```

## Limitations

- The bundled dataset is compact and template-heavy by design, so tuned models
  learn the answer format strongly. For production use, swap in a larger, more
  diverse financial corpus.
- Perplexity reduction shows the model has learned the target style and content;
  it is not a substitute for a task-specific accuracy benchmark.
- Numeric answers can still contain small arithmetic slips: fine-tuning teaches
  format and reasoning patterns, not exact calculator behaviour.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and
the checks that must pass (`ruff format`, `ruff check`, `pytest` at 100%
coverage), and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community standards.
Security issues: see [SECURITY.md](SECURITY.md).

## Licence

Released under the [MIT Licence](LICENSE).

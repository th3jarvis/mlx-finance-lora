"""Shared helpers for the mlx-finance-lora pipeline.

Keeps config loading, path resolution and Hugging Face environment setup in one
place so the individual scripts stay small and focused.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]  # project root (src/mlx_finance_lora/ -> up 2)
CONFIG_DIR = ROOT / "configs"
CONFIG_PATH = CONFIG_DIR / "models.yaml"


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def setup_hf_env() -> None:
    """Configure the Hugging Face / TLS environment.

    - Online by default (models and data download from the hub). Set
      SLM_OFFLINE=1 to run entirely from the local cache with no network.
    - Behind a TLS-intercepting proxy, Python's certifi bundle misses the proxy
      root CA. If a bundle produced from the system keychain
      (mac-ca-bundle.pem) exists, point requests/openssl at it.
    """
    if os.environ.get("SLM_OFFLINE") == "1":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    for candidate in (ROOT / "mac-ca-bundle.pem", ROOT / ".venv" / "mac-ca-bundle.pem"):
        if candidate.exists():
            os.environ.setdefault("REQUESTS_CA_BUNDLE", str(candidate))
            os.environ.setdefault("SSL_CERT_FILE", str(candidate))
            break


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
_REQUIRED = {
    "dataset": [
        "source",
        "hf_repo",
        "bundled",
        "numeric_per_type",
        "valid_frac",
        "test_frac",
        "system_prompt",
    ],
    "train": [
        "fine_tune_type",
        "num_layers",
        "batch_size",
        "iters",
        "learning_rate",
        "max_seq_length",
        "steps_per_report",
        "steps_per_eval",
        "val_batches",
        "save_every",
        "grad_checkpoint",
        "lora",
    ],
    "eval": [
        "max_gen_tokens",
        "ppl_max_examples",
        "num_samples",
        "temperature",
        "repetition_penalty",
        "repetition_context_size",
    ],
    "generate": ["max_tokens", "temperature", "repetition_penalty", "repetition_context_size"],
    "publish": ["repo_prefix", "private"],
}


def validate_config(cfg: dict[str, Any]) -> None:
    """Fail early with a clear message if the config is missing anything."""
    problems: list[str] = []
    for section, keys in _REQUIRED.items():
        if section not in cfg:
            problems.append(f"missing section '{section}'")
            continue
        for key in keys:
            if key not in cfg[section]:
                problems.append(f"{section}.{key} is missing")
    for key in ("rank", "scale", "dropout"):
        if "lora" in cfg.get("train", {}) and key not in cfg["train"]["lora"]:
            problems.append(f"train.lora.{key} is missing")
    if not (cfg.get("benchmark") or {}).get("seeds"):
        problems.append("benchmark.seeds must be a non-empty list")
    models = cfg.get("models")
    if not models:
        problems.append("models: must list at least one model")
    else:
        for i, m in enumerate(models):
            for key in ("name", "repo"):
                if key not in m:
                    problems.append(f"models[{i}].{key} is missing")
    if problems:
        raise ValueError("Invalid config:\n  - " + "\n  - ".join(problems))


def load_config(path: str | Path | None = None, validate: bool = True) -> dict[str, Any]:
    with open(path or CONFIG_PATH) as fh:
        cfg = yaml.safe_load(fh)
    if validate:
        validate_config(cfg)
    return cfg


def load_yaml(filename: str) -> dict[str, Any]:
    """Load any config file from the configs/ directory by name."""
    with open(CONFIG_DIR / filename) as fh:
        return yaml.safe_load(fh)


def merged_train_config(cfg: dict[str, Any], model_entry: dict[str, Any]) -> dict[str, Any]:
    """Shared train hyperparameters with the model's overrides applied on top."""
    train = copy.deepcopy(cfg["train"])
    train.update(model_entry.get("overrides") or {})
    return train


def select_models(cfg: dict[str, Any], name: str | None) -> list[dict[str, Any]]:
    """Resolve a --model argument to a list of model entries.

    name is None or 'all'  -> every enabled model
    name is a model name    -> that single model (even if disabled)
    """
    models = cfg["models"]
    if name in (None, "all"):
        return [m for m in models if m.get("enabled", False)]
    for m in models:
        if m["name"] == name:
            return [m]
    known = ", ".join(m["name"] for m in models)
    raise SystemExit(f"Unknown model '{name}'. Known models: {known}")


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
def sampler_kwargs(
    temp: float = 0.0, repetition_penalty: float = 1.15, repetition_context_size: int = 30
) -> dict:
    """Sampler + logits processors for mlx_lm.generate.

    A repetition penalty is important here: the compact, template-heavy
    financial dataset makes tuned models prone to looping without it. temp=0 is
    greedy (deterministic), which is what evaluation uses for reproducibility.
    """
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    return {
        "sampler": make_sampler(temp=temp),
        "logits_processors": make_logits_processors(
            repetition_penalty=repetition_penalty,
            repetition_context_size=repetition_context_size,
        ),
    }


def sampler_from(section: dict) -> dict:
    """Build sampler kwargs from a config section (eval: or generate:).

    Reads the keys directly so the config is authoritative: a missing key is a
    config error, not a silent fallback.
    """
    return sampler_kwargs(
        temp=section["temperature"],
        repetition_penalty=section["repetition_penalty"],
        repetition_context_size=section["repetition_context_size"],
    )


# --------------------------------------------------------------------------- #
# Paths. Derived from ROOT at call time so tests can redirect via monkeypatch.
#   outputs/  -> generated run artifacts (gitignored)
#   docs/     -> published report: charts, comparison.md, report.html (tracked)
# --------------------------------------------------------------------------- #
def adapter_dir(name: str, seed: int | None = None) -> Path:
    base = ROOT / "outputs" / "adapters" / name
    return base if seed is None else base / f"seed{seed}"


def results_path(name: str, suffix: str = ".json", seed: int | None = None) -> Path:
    stem = name if seed is None else f"{name}_s{seed}"
    return ROOT / "outputs" / "results" / f"{stem}{suffix}"


def data_dir() -> Path:
    return ROOT / "outputs" / "data"


def fused_dir() -> Path:
    return ROOT / "outputs" / "fused_models"


def docs_dir() -> Path:
    return ROOT / "docs"


# --------------------------------------------------------------------------- #
# Results aggregation (single run or multi-seed benchmark)
# --------------------------------------------------------------------------- #
def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def load_model_result(name: str) -> dict[str, Any] | None:
    """Return a normalised result for a model, aggregating seeds if present.

    Looks for per-seed files (results/<name>_s<seed>.json) first; if none, falls
    back to a single results/<name>.json. Returns None if nothing exists. The
    returned dict always carries mean values plus `tuned_std`, `reduction_std`
    and `n_seeds`, so callers do not need to know whether it was a benchmark.
    """
    import json

    # Match per-seed eval results (<name>_s<seed>.json) but not the training
    # metrics files (<name>_s<seed>_train.json).
    results_root = results_path(name).parent
    seed_files = sorted(
        p for p in results_root.glob(f"{name}_s*.json") if not p.name.endswith("_train.json")
    )
    if seed_files:
        runs = [json.loads(p.read_text()) for p in seed_files]
    elif results_path(name).exists():
        runs = [json.loads(results_path(name).read_text())]
    else:
        return None

    tuned = [r["tuned_test_perplexity"] for r in runs]
    reduction = [
        r["perplexity_reduction_pct"] for r in runs if r["perplexity_reduction_pct"] is not None
    ]
    base = [r["base_test_perplexity"] for r in runs]
    gen = [r["gen_tokens_per_sec"] for r in runs]
    first = runs[0]
    return {
        "name": name,
        "n_seeds": len(runs),
        "base_test_perplexity": round(_mean(base), 3),
        "tuned_test_perplexity": round(_mean(tuned), 3),
        "tuned_std": round(_std(tuned), 3),
        "perplexity_reduction_pct": round(_mean(reduction), 1) if reduction else None,
        "reduction_std": round(_std(reduction), 1) if reduction else None,
        "gen_tokens_per_sec": round(_mean(gen), 1),
        "train": first.get("train", {}),
        "samples": first.get("samples", []),
    }

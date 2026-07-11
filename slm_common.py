"""Shared helpers for the slm-training pipeline.

Keeps config loading, path resolution and Hugging Face environment setup in one
place so the individual scripts stay small and focused.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
CONFIG_PATH = CONFIG_DIR / "models.yaml"


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def setup_hf_env() -> None:
    """Configure the Hugging Face / TLS environment for this machine.

    Two things this environment needs:

    1. Offline mode. Outbound access to huggingface.co is blocked here, so we
       run against the local model cache. Set SLM_ONLINE=1 to opt back into
       network access (e.g. to download a new model on a connected machine).
    2. A CA bundle. When network *is* used behind a TLS-intercepting proxy,
       Python's certifi bundle misses the proxy root CA. If a bundle produced
       from the system keychain exists we point requests/openssl at it.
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
# Paths
# --------------------------------------------------------------------------- #
def adapter_dir(name: str) -> Path:
    return ROOT / "adapters" / name


def results_path(name: str, suffix: str = ".json") -> Path:
    return ROOT / "results" / f"{name}{suffix}"


def data_dir() -> Path:
    return ROOT / "data"

"""Fine-tune one or more models with LoRA via mlx-lm.

For each selected model this script:
  1. writes an mlx-lm LoRA config YAML from configs/models.yaml,
  2. runs `mlx_lm.lora` (downloading the model if needed, or from the cache),
  3. parses the training log for final validation loss and throughput,
  4. saves the adapter to adapters/<name>/ and metrics to results/<name>_train.json.

Usage:
    python train.py                    # all enabled models
    python train.py --model qwen2.5-1.5b
    python train.py --model all --seed 43   # per-seed run for benchmarking
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

from . import slm_common as C

VAL_RE = re.compile(r"Val loss ([\d.]+)")
TRAIN_RE = re.compile(r"Train loss ([\d.]+).*?Tokens/sec ([\d.]+)")


def write_lora_config(model_entry: dict, cfg: dict, seed: int | None = None) -> Path:
    t = C.merged_train_config(cfg, model_entry)
    name = model_entry["name"]
    train_seed = cfg["seed"] if seed is None else seed
    adapter_path = C.adapter_dir(name, seed)
    adapter_path.mkdir(parents=True, exist_ok=True)

    lora_cfg = {
        "model": model_entry["repo"],
        "train": True,
        "data": str(C.data_dir()),
        "seed": train_seed,
        "fine_tune_type": t["fine_tune_type"],
        "num_layers": t["num_layers"],
        "batch_size": t["batch_size"],
        "iters": t["iters"],
        "learning_rate": float(t["learning_rate"]),
        "max_seq_length": t["max_seq_length"],
        "steps_per_report": t["steps_per_report"],
        "steps_per_eval": t["steps_per_eval"],
        "val_batches": t["val_batches"],
        "save_every": t["save_every"],
        "grad_checkpoint": t["grad_checkpoint"],
        "adapter_path": str(adapter_path),
        "lora_parameters": {
            "rank": t["lora"]["rank"],
            "scale": float(t["lora"]["scale"]),
            "dropout": float(t["lora"]["dropout"]),
        },
    }
    out = adapter_path / "lora_config.yaml"
    with open(out, "w") as fh:
        yaml.safe_dump(lora_cfg, fh, sort_keys=False)
    return out


def parse_log(text: str) -> dict:
    val_losses = [float(m) for m in VAL_RE.findall(text)]
    throughputs = [float(m.group(2)) for m in TRAIN_RE.finditer(text)]
    train_losses = [float(m.group(1)) for m in TRAIN_RE.finditer(text)]
    return {
        "final_val_loss": val_losses[-1] if val_losses else None,
        "first_val_loss": val_losses[0] if val_losses else None,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "mean_tokens_per_sec": (
            round(sum(throughputs) / len(throughputs), 1) if throughputs else None
        ),
    }


def train_one(model_entry: dict, cfg: dict, seed: int | None = None) -> dict:
    name = model_entry["name"]
    tag = name if seed is None else f"{name} (seed {seed})"
    print(f"\n{'=' * 70}\nTraining {tag}  ({model_entry['repo']})\n{'=' * 70}")

    config_path = write_lora_config(model_entry, cfg, seed)
    log_path = C.results_path(name, "_train.log", seed)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-m", "mlx_lm", "lora", "-c", str(config_path)]
    start = time.time()
    captured: list[str] = []
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    ) as proc:
        for line in proc.stdout:  # stream + capture
            sys.stdout.write(line)
            captured.append(line)
        proc.wait()
        if proc.returncode != 0:
            raise SystemExit(f"Training failed for {name} (exit {proc.returncode})")
    elapsed = time.time() - start

    text = "".join(captured)
    log_path.write_text(text)

    t = C.merged_train_config(cfg, model_entry)
    metrics = {
        "name": name,
        "repo": model_entry["repo"],
        "train_seconds": round(elapsed, 1),
        "iters": t["iters"],
        "batch_size": t["batch_size"],
        "num_layers": t["num_layers"],
        "lora_rank": t["lora"]["rank"],
        **parse_log(text),
    }
    out = C.results_path(name, "_train.json", seed)
    out.write_text(json.dumps(metrics, indent=2))
    print(
        f"\n{name}: trained in {elapsed:.1f}s, "
        f"val loss {metrics['first_val_loss']} -> {metrics['final_val_loss']}"
    )
    print(f"Metrics -> {out}")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="all", help="model name or 'all'")
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="training seed; sets a per-seed adapter path for benchmarking",
    )
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    C.setup_hf_env()
    cfg = C.load_config(args.config)

    data = C.data_dir()
    if not (data / "train.jsonl").exists():
        raise SystemExit("No data/train.jsonl found. Run `python prepare_data.py` first.")

    models = C.select_models(cfg, args.model)
    if not models:
        raise SystemExit("No enabled models to train. Check configs/models.yaml.")

    for m in models:
        train_one(m, cfg, args.seed)


if __name__ == "__main__":
    main()

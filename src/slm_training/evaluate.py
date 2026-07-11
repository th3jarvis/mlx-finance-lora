"""Evaluate fine-tuned models against their base checkpoints.

For each selected model this computes, on the held-out test split:
  - completion-only perplexity for the base model and the LoRA-tuned model,
  - generation throughput (tokens/sec),
  - side-by-side sample answers (base vs tuned) on held-out prompts.

Results are written to results/<name>.json and merged with the training
metrics produced by train.py.

Usage:
    python evaluate.py                 # all enabled models
    python evaluate.py --model qwen2.5-1.5b
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import generate, load

from . import slm_common as C


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def completion_perplexity(model, tokenizer, examples: list[dict], max_examples: int) -> float:
    """Average perplexity over the assistant (completion) tokens only."""
    total_loss, total_tokens = 0.0, 0
    for ex in examples[:max_examples]:
        messages = ex["messages"]
        prompt_ids = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True)
        full_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=False)
        start = len(prompt_ids)
        if start < 1 or start >= len(full_ids):
            continue

        inp = mx.array(full_ids)[None]
        logits = model(inp)[0].astype(mx.float32)  # (T, V)
        pred = logits[start - 1 : -1]  # predicts tokens start..T-1
        tgt = mx.array(full_ids[start:])
        losses = nn.losses.cross_entropy(pred, tgt, reduction="none")
        mx.eval(losses)
        total_loss += float(losses.sum().item())
        total_tokens += int(tgt.size)
    if total_tokens == 0:
        return float("nan")
    return math.exp(total_loss / total_tokens)


def measure_generation(model, tokenizer, prompt_messages, max_tokens, sampler):
    prompt = tokenizer.apply_chat_template(
        prompt_messages, add_generation_prompt=True, tokenize=False
    )
    t0 = time.time()
    text = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        verbose=False,
        **sampler,
    )
    dt = time.time() - t0
    n_tok = len(tokenizer.encode(text))
    return text.strip(), (n_tok / dt if dt > 0 else 0.0)


def evaluate_one(model_entry: dict, cfg: dict, test: list[dict], seed: int | None = None) -> dict:
    name = model_entry["name"]
    repo = model_entry["repo"]
    ecfg = cfg["eval"]
    sampler = C.sampler_from(ecfg)
    adapter = C.adapter_dir(name, seed)
    tag = name if seed is None else f"{name} (seed {seed})"
    print(f"\n{'=' * 70}\nEvaluating {tag}  ({repo})\n{'=' * 70}")

    # Fixed set of held-out prompts for qualitative comparison.
    n_samples = ecfg["num_samples"]
    sample_msgs = [ex["messages"][:-1] for ex in test[:n_samples]]
    sample_refs = [ex["messages"][-1]["content"] for ex in test[:n_samples]]

    # --- Base model ---------------------------------------------------------
    print("Loading base model ...")
    model, tok = load(repo)
    base_ppl = completion_perplexity(model, tok, test, ecfg["ppl_max_examples"])
    print(f"Base test perplexity: {base_ppl:.3f}")
    base_samples, base_tps = [], []
    for msgs in sample_msgs:
        txt, tps = measure_generation(model, tok, msgs, ecfg["max_gen_tokens"], sampler)
        base_samples.append(txt)
        base_tps.append(tps)
    del model
    gc.collect()
    mx.clear_cache()

    # --- Tuned model --------------------------------------------------------
    if not adapter.exists():
        raise SystemExit(f"No adapter found at {adapter}. Run train.py first.")
    print("Loading LoRA-tuned model ...")
    model, tok = load(repo, adapter_path=str(adapter))
    tuned_ppl = completion_perplexity(model, tok, test, ecfg["ppl_max_examples"])
    print(f"Tuned test perplexity: {tuned_ppl:.3f}")
    tuned_samples, tuned_tps = [], []
    for msgs in sample_msgs:
        txt, tps = measure_generation(model, tok, msgs, ecfg["max_gen_tokens"], sampler)
        tuned_samples.append(txt)
        tuned_tps.append(tps)
    del model
    gc.collect()
    mx.clear_cache()

    ppl_delta = None
    if base_ppl and not math.isnan(base_ppl) and base_ppl > 0:
        ppl_delta = round((base_ppl - tuned_ppl) / base_ppl * 100, 1)

    result = {
        "name": name,
        "repo": repo,
        "test_examples_used": min(len(test), ecfg["ppl_max_examples"]),
        "base_test_perplexity": round(base_ppl, 3),
        "tuned_test_perplexity": round(tuned_ppl, 3),
        "perplexity_reduction_pct": ppl_delta,
        "gen_tokens_per_sec": round(sum(tuned_tps) / len(tuned_tps), 1),
        "samples": [
            {
                "prompt": msgs[-1]["content"],
                "reference": ref,
                "base": b,
                "tuned": tnd,
            }
            for msgs, ref, b, tnd in zip(
                sample_msgs, sample_refs, base_samples, tuned_samples, strict=True
            )
        ],
    }

    # Merge in training metrics if present.
    train_json = C.results_path(name, "_train.json", seed)
    if train_json.exists():
        result["train"] = json.loads(train_json.read_text())

    out = C.results_path(name, ".json", seed)
    out.write_text(json.dumps(result, indent=2))
    print(
        f"\n{name}: perplexity {base_ppl:.2f} -> {tuned_ppl:.2f} "
        f"({ppl_delta}% lower). Results -> {out}"
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="all", help="model name or 'all'")
    ap.add_argument("--seed", type=int, default=None, help="evaluate a per-seed adapter")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    C.setup_hf_env()
    cfg = C.load_config(args.config)

    test_path = C.data_dir() / "test.jsonl"
    if not test_path.exists():
        raise SystemExit("No data/test.jsonl found. Run `python prepare_data.py` first.")
    test = read_jsonl(test_path)

    for m in C.select_models(cfg, args.model):
        evaluate_one(m, cfg, test, args.seed)


if __name__ == "__main__":
    main()

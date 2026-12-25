"""Prepare the financial instruction dataset in MLX chat format.

Writes data/{train,valid,test}.jsonl where each line is a plain user/assistant
conversation (the system prompt is folded into the user turn for portability):
    {"messages": [{"role": "user", ...},
                  {"role": "assistant", ...}]}

Source selection (defaults to dataset.source in the config; --source overrides):
  bundled : use the version-controlled local seed dataset
  hf      : download the configured HF dataset, falling back to bundled if the
            hub is unreachable
"""

from __future__ import annotations

import argparse
import json
import random

from . import finance_dataset
from . import slm_common as C


def _to_messages(instruction: str, output: str, system: str) -> dict:
    # Fold the system prompt into the user turn. This keeps the data to a plain
    # user/assistant conversation, which every chat template accepts (including
    # Mistral, whose template rejects a dedicated system role).
    system = system.strip()
    user = f"{system}\n\n{instruction.strip()}" if system else instruction.strip()
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": output.strip()},
        ]
    }


def _load_bundled(cfg) -> list[dict[str, str]]:
    """Build (and cache to disk) the bundled seed dataset."""
    bundled = C.ROOT / cfg["dataset"]["bundled"]
    examples = finance_dataset.build_examples(
        seed=cfg["seed"],
        numeric_per_type=cfg["dataset"]["numeric_per_type"],
        ranges=C.load_yaml("dataset_ranges.yaml"),
    )
    bundled.parent.mkdir(parents=True, exist_ok=True)
    with open(bundled, "w") as fh:
        for e in examples:
            fh.write(json.dumps(e) + "\n")
    print(f"Bundled seed dataset: {len(examples)} examples -> {bundled}")
    return examples


def _load_hf(cfg) -> list[dict[str, str]]:
    """Best-effort load of the configured HF finance dataset."""
    from datasets import load_dataset

    repo = cfg["dataset"]["hf_repo"]
    print(f"Attempting to load Hugging Face dataset '{repo}' ...")
    ds = load_dataset(repo, split="train")
    examples = []
    for row in ds:
        instruction = (row.get("instruction") or "").strip()
        context = (row.get("input") or "").strip()
        output = (row.get("output") or row.get("text") or "").strip()
        if not instruction or not output:
            continue
        if context:
            instruction = f"{instruction}\n\n{context}"
        examples.append({"instruction": instruction, "output": output})
    print(f"Loaded {len(examples)} usable examples from {repo}")
    return examples


def _dedup(examples: list[dict[str, str]]) -> list[dict[str, str]]:
    seen, out = set(), []
    for e in examples:
        key = e["instruction"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out


def split_examples(examples: list, valid_frac: float, test_frac: float):
    """Split into (train, valid, test). At least one example per eval split."""
    n = len(examples)
    n_test = max(1, int(n * test_frac))
    n_valid = max(1, int(n * valid_frac))
    test = examples[:n_test]
    valid = examples[n_test : n_test + n_valid]
    train = examples[n_test + n_valid :]
    return train, valid, test


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--source",
        choices=["bundled", "hf"],
        default=None,
        help="override dataset.source from the config",
    )
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    C.setup_hf_env()
    cfg = C.load_config(args.config)
    dcfg = cfg["dataset"]
    system = dcfg["system_prompt"]
    source = args.source or dcfg["source"]

    if source == "hf":
        try:
            examples = _load_hf(cfg)
        except Exception as exc:  # offline / gated / network blocked
            print(f"HF load failed ({type(exc).__name__}: {exc}).")
            print("Falling back to the bundled seed dataset.")
            examples = _load_bundled(cfg)
    else:
        examples = _load_bundled(cfg)

    examples = _dedup(examples)

    rng = random.Random(cfg["seed"])
    rng.shuffle(examples)

    cap = dcfg.get("max_samples")
    if cap:
        examples = examples[:cap]

    n = len(examples)
    train, valid, test = split_examples(examples, dcfg["valid_frac"], dcfg["test_frac"])

    out_dir = C.data_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in (("train", train), ("valid", valid), ("test", test)):
        path = out_dir / f"{split_name}.jsonl"
        with open(path, "w") as fh:
            for r in rows:
                fh.write(json.dumps(_to_messages(r["instruction"], r["output"], system)) + "\n")
        print(f"  {split_name:5s}: {len(rows):4d} -> {path}")

    print(f"Total {n} examples (train {len(train)}, valid {len(valid)}, test {len(test)})")


if __name__ == "__main__":
    main()

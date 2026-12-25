"""Publish trained LoRA adapters to the Hugging Face Hub.

Each model's adapter is uploaded to <user>/<prefix>-<model> so the fine-tuned
weights are shareable and reproducible, with a generated model card.

Usage:
    slm-push                        # all enabled models, default seed
    slm-push --model qwen2.5-1.5b
    slm-push --seed 43
    slm-push --dry-run              # show what would be uploaded, no network
"""

from __future__ import annotations

import argparse

from . import slm_common as C


def _model_card(name: str, repo_id: str, model_entry: dict, cfg: dict) -> str:
    base = model_entry["repo"]
    r = C.load_model_result(name)
    metrics = ""
    if r is not None:
        metrics = (
            f"- Test perplexity: {r['base_test_perplexity']} (base) to "
            f"{r['tuned_test_perplexity']} (tuned), across {r['n_seeds']} seed(s).\n"
        )
    return (
        f"---\nbase_model: {base}\nlibrary_name: mlx\ntags:\n  - lora\n  - mlx\n"
        f"  - finance\n---\n\n"
        f"# {repo_id}\n\n"
        f"LoRA adapter fine-tuning [`{base}`]({'https://huggingface.co/' + base}) "
        f"on the [`{cfg['dataset']['hf_repo']}`]"
        f"(https://huggingface.co/datasets/{cfg['dataset']['hf_repo']}) financial "
        f"instruction dataset with [MLX](https://github.com/ml-explore/mlx).\n\n"
        f"{metrics}\n"
        f"## Use\n\n```python\nfrom mlx_lm import load, generate\n"
        f'model, tok = load("{base}", adapter_path="<downloaded-adapter-dir>")\n```\n\n'
        f"Produced by [mlx-finance-lora](https://github.com/th3jarvis/mlx-finance-lora).\n"
    )


def push_one(model_entry: dict, cfg: dict, seed: int | None, user: str, dry_run: bool) -> str:
    name = model_entry["name"]
    adapter = C.adapter_dir(name, seed)
    if not adapter.exists():
        raise SystemExit(f"No adapter at {adapter}. Train it first (slm-train).")

    prefix = cfg["publish"]["repo_prefix"]
    repo_id = f"{user}/{prefix}-{name}"
    if dry_run:
        print(f"[dry-run] would push {adapter} -> {repo_id}")
        return repo_id

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, private=cfg["publish"]["private"], exist_ok=True)
    # Upload only the final adapter + config, not intermediate checkpoints
    # (0000123_adapters.safetensors), per-seed subdirs, or internal yaml.
    api.upload_folder(
        folder_path=str(adapter),
        repo_id=repo_id,
        ignore_patterns=["seed*", "0*_adapters.safetensors", "*.yaml"],
    )
    api.upload_file(
        path_or_fileobj=_model_card(name, repo_id, model_entry, cfg).encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
    )
    print(f"pushed {name} -> https://huggingface.co/{repo_id}")
    return repo_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="all", help="model name or 'all'")
    ap.add_argument("--seed", type=int, default=None, help="which per-seed adapter to push")
    ap.add_argument("--user", default=None, help="HF user/org (default: whoami)")
    ap.add_argument("--dry-run", action="store_true", help="print actions, no network")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    C.setup_hf_env()
    cfg = C.load_config(args.config)

    user = args.user
    if user is None and not args.dry_run:
        from huggingface_hub import HfApi

        user = HfApi().whoami()["name"]
    user = user or "<user>"

    for m in C.select_models(cfg, args.model):
        push_one(m, cfg, args.seed, user, args.dry_run)


if __name__ == "__main__":
    main()

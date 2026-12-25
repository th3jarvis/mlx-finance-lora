"""Chat with a fine-tuned model (base + LoRA adapter).

Usage:
    python generate.py --model qwen2.5-1.5b --prompt "What is a REIT?"
    python generate.py --model qwen2.5-1.5b            # interactive REPL
    python generate.py --model qwen2.5-1.5b --base     # skip adapter (base model)
"""

from __future__ import annotations

import argparse

from mlx_lm import generate, load

from . import slm_common as C


def resolve(cfg, name: str) -> dict:
    for m in cfg["models"]:
        if m["name"] == name:
            return m
    known = ", ".join(m["name"] for m in cfg["models"])
    raise SystemExit(f"Unknown model '{name}'. Known: {known}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="model name from the config")
    ap.add_argument("--prompt", default=None, help="single prompt; omit for REPL")
    ap.add_argument("--base", action="store_true", help="use base model without the adapter")
    ap.add_argument(
        "--max-tokens", type=int, default=None, help="override generate.max_tokens from config"
    )
    ap.add_argument(
        "--temp",
        type=float,
        default=None,
        help="override generate.temperature from config (0 = greedy)",
    )
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    C.setup_hf_env()
    cfg = C.load_config(args.config)
    entry = resolve(cfg, args.model)
    system = cfg["dataset"]["system_prompt"].strip()

    # Config defaults, overridable on the command line.
    gcfg = dict(cfg["generate"])
    if args.temp is not None:
        gcfg["temperature"] = args.temp
    max_tokens = args.max_tokens if args.max_tokens is not None else gcfg["max_tokens"]
    sampler = C.sampler_from(gcfg)

    adapter = C.adapter_dir(entry["name"])
    if args.base or not adapter.exists():
        print(f"Loading base model {entry['repo']} ...")
        model, tok = load(entry["repo"])
    else:
        print(f"Loading {entry['repo']} + adapter {adapter} ...")
        model, tok = load(entry["repo"], adapter_path=str(adapter))

    def answer(user_text: str) -> None:
        # Fold the system prompt into the user turn, matching the training data
        # and staying portable across chat templates (e.g. Mistral).
        messages = [{"role": "user", "content": f"{system}\n\n{user_text}"}]
        prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        generate(model, tok, prompt=prompt, max_tokens=max_tokens, verbose=True, **sampler)

    if args.prompt:
        answer(args.prompt)
        return

    print("Interactive chat. Type 'exit' or Ctrl-C to quit.")
    try:
        while True:
            user_text = input("\nyou> ").strip()
            if user_text.lower() in {"exit", "quit"}:
                break
            if user_text:
                answer(user_text)
    except (EOFError, KeyboardInterrupt):
        print("\nbye")


if __name__ == "__main__":
    main()

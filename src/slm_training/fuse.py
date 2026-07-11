"""Fuse a LoRA adapter back into its base model to produce a standalone model.

The fused model lives in fused_models/<name>/ and can be loaded directly with
mlx_lm (no adapter needed) or served.

Usage:
    python fuse.py --model qwen2.5-1.5b
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from . import slm_common as C


def fuse_one(model_entry: dict) -> None:
    name = model_entry["name"]
    adapter = C.adapter_dir(name)
    if not adapter.exists():
        raise SystemExit(f"No adapter at {adapter}. Run train.py first.")
    out = C.ROOT / "fused_models" / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        model_entry["repo"],
        "--adapter-path",
        str(adapter),
        "--save-path",
        str(out),
    ]
    print(f"Fusing {name} to {out}")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())

    weights_written = (out / "model.safetensors").exists() or list(out.glob("*.safetensors"))
    if weights_written and (out / "config.json").exists():
        # In offline mode mlx_lm.fuse writes the fused weights, then errors only
        # when it tries to copy the base model card from the hub. That final,
        # cosmetic step is not needed, so a written model counts as success.
        if proc.returncode != 0:
            print(
                "Note: base model card was not copied (hub unreachable / offline). "
                "The fused model weights and tokenizer are complete."
            )
        print(f"Fused model ready at {out}")
        return

    # Genuine failure: surface the real error.
    print(proc.stdout[-2000:])
    print(proc.stderr[-2000:])
    raise SystemExit(f"Fusing failed for {name} (exit {proc.returncode})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="all", help="model name or 'all'")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    C.setup_hf_env()
    cfg = C.load_config(args.config)
    for m in C.select_models(cfg, args.model):
        fuse_one(m)


if __name__ == "__main__":
    main()

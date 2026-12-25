"""Aggregate per-model results into a comparison report.

Reads results/<name>.json for every model in the registry, writes
results/comparison.md, and injects the same tables into README.md between the
<!-- RESULTS:START --> and <!-- RESULTS:END --> markers.

Usage:
    python compare.py
"""

from __future__ import annotations

from . import slm_common as C

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def _fmt(v, suffix=""):
    return f"{v}{suffix}" if v is not None else "n/a"


def _pm(mean, std, n_seeds, suffix=""):
    """Format a value as 'mean' or 'mean ±std' when there is more than one seed."""
    if mean is None:
        return "n/a"
    if n_seeds > 1 and std:
        return f"{mean} ±{std}{suffix}"
    return f"{mean}{suffix}"


def _config_summary(cfg) -> list[str]:
    """A 'Setup' block: dataset size and run configuration for the report."""
    d = cfg.get("dataset", {})
    train = cfg.get("train", {})
    seeds = (cfg.get("benchmark") or {}).get("seeds", [])
    counts = {}
    for split in ("train", "valid", "test"):
        p = C.data_dir() / f"{split}.jsonl"
        counts[split] = sum(1 for _ in open(p)) if p.exists() else "?"
    lora = train.get("lora", {})
    return [
        "### Setup",
        "",
        f"- Dataset: `{d.get('hf_repo', '?')}` ({d.get('source', '?')}), capped at "
        f"`max_samples` = {d.get('max_samples', '?')} → "
        f"train {counts['train']}, valid {counts['valid']}, test {counts['test']}.",
        f"- Training: {train.get('iters', '?')} iters, LoRA rank "
        f"{lora.get('rank', '?')}, {train.get('num_layers', '?')} layers "
        f"(some models override batch size or learning rate).",
        f"- Evaluation: perplexity on up to {cfg.get('eval', {}).get('ppl_max_examples', '?')} "
        f"held-out test examples.",
        f"- Seeds: {len(seeds)} ({', '.join(map(str, seeds))})." if seeds else "- Seeds: 1.",
        "",
    ]


def build_report(cfg) -> str:
    rows = []
    samples_blocks = []
    for m in cfg["models"]:
        name = m["name"]
        r = C.load_model_result(name)
        if r is None:
            enabled = m.get("enabled", False)
            note = "not yet run" if enabled else "disabled"
            rows.append(f"| `{name}` | {m['repo']} | {note} | - | - | - | - | - |")
            continue

        t = r.get("train", {})
        n = r["n_seeds"]
        status = "trained" if n == 1 else f"trained (×{n} seeds)"
        rows.append(
            "| `{name}` | {repo} | {status} | {params} | {tt} | {bppl} | {tppl} | {red} |".format(
                name=name,
                repo=m["repo"],
                status=status,
                params=_fmt(
                    t.get("lora_rank") and f"rank {t['lora_rank']}, {t.get('num_layers')} layers"
                ),
                tt=_fmt(t.get("train_seconds"), "s"),
                bppl=_fmt(r.get("base_test_perplexity")),
                tppl=_pm(r.get("tuned_test_perplexity"), r.get("tuned_std"), n),
                red=_pm(r.get("perplexity_reduction_pct"), r.get("reduction_std"), n, "%"),
            )
        )

        # Detailed metrics + one sample.
        block = [f"### `{name}` ({m['repo']})", ""]
        block.append(f"- Base model: {m['repo']}")
        if t:
            block.append(
                f"- Training: {t.get('iters')} iters, batch {t.get('batch_size')}, "
                f"{t.get('num_layers')} LoRA layers (rank {t.get('lora_rank')}), "
                f"{_fmt(t.get('train_seconds'), 's')} wall time, "
                f"{_fmt(t.get('mean_tokens_per_sec'), ' tok/s')} training throughput"
            )
            block.append(
                f"- Validation loss: {_fmt(t.get('first_val_loss'))} to "
                f"{_fmt(t.get('final_val_loss'))}"
            )
        block.append(
            f"- Test perplexity (completion-only): "
            f"{_fmt(r.get('base_test_perplexity'))} to "
            f"{_fmt(r.get('tuned_test_perplexity'))} "
            f"({_fmt(r.get('perplexity_reduction_pct'), '%')} lower)"
        )
        block.append(f"- Generation throughput: {_fmt(r.get('gen_tokens_per_sec'), ' tok/s')}")
        if r.get("samples"):
            s = r["samples"][0]
            block += [
                "",
                f"Sample prompt: *{s['prompt']}*",
                "",
                f"- Reference: {s['reference']}",
                f"- Base: {s['base']}",
                f"- Tuned: {s['tuned']}",
            ]
        samples_blocks.append("\n".join(block))

    table = [
        "| Model | Base checkpoint | Status | LoRA | Train time | Base PPL | Tuned PPL | PPL reduction |",  # noqa: E501
        "|-------|-----------------|--------|------|-----------|----------|-----------|---------------|",
        *rows,
    ]

    charts_section = [
        "### Charts",
        "",
        "![Test perplexity: base vs fine-tuned](docs/chart_perplexity.svg)",
        "",
        "![Perplexity reduction](docs/chart_reduction.svg)",
        "",
        "![Training wall time](docs/chart_traintime.svg)",
        "",
        "![Generation throughput](docs/chart_throughput.svg)",
        "",
        "An interactive dashboard with the same charts is at "
        "[`docs/report.html`](docs/report.html).",
        "",
    ]

    report = [
        "## Results",
        "",
        "Fine-tuning financial instruction data with LoRA on Apple MLX. "
        "Perplexity is measured on held-out test answers (lower is better); "
        "a reduction means the tuned model predicts the reference answers "
        "more confidently than the base model. Loss and perplexity "
        "figures are shown as base value to tuned value.",
        "",
        *_config_summary(cfg),
        *table,
        "",
        *charts_section,
        "### Per-model detail",
        "",
        *[b + "\n" for b in samples_blocks],
    ]
    return "\n".join(report).rstrip() + "\n"


def inject_into_readme(report: str) -> None:
    readme = C.ROOT / "README.md"
    if not readme.exists():
        return
    text = readme.read_text()
    if START in text and END in text:
        pre = text.split(START)[0]
        post = text.split(END)[1]
        text = f"{pre}{START}\n\n{report}\n{END}{post}"
        readme.write_text(text)
        print("Injected results into README.md")


def main() -> None:
    cfg = C.load_config()
    docs = C.docs_dir()
    docs.mkdir(parents=True, exist_ok=True)

    # Generate the bar charts first so the markdown can reference them.
    try:
        from . import report

        charts, results = report.build(cfg)
        for name, svg in charts.items():
            (docs / f"{name}.svg").write_text(svg)
        report.write_html(charts, results)
    except SystemExit as exc:
        print(f"Skipping charts: {exc}")

    md = build_report(cfg)
    out = docs / "comparison.md"
    out.write_text(md)
    print(f"Wrote {out}")
    inject_into_readme(md)


if __name__ == "__main__":
    main()

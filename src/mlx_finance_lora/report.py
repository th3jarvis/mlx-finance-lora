"""Render the model comparison as bar charts.

Reads the per-model results and writes the published report into docs/:
  - docs/chart_perplexity.svg     base vs tuned test perplexity (grouped)
  - docs/chart_reduction.svg      perplexity reduction (%)
  - docs/chart_traintime.svg      training wall time (s)
  - docs/chart_throughput.svg     generation throughput (tok/s)
  - docs/report.html              self-contained dashboard with all charts

Charts are hand-written SVG: no matplotlib, no network, fully offline. GitHub
renders the standalone SVG files, so they can be embedded in the README.

Usage:
    slm-report
"""

from __future__ import annotations

import html

from . import slm_common as C

# Presentation is loaded from configs/report.yaml (single source of theme).
_THEME = C.load_yaml("report.yaml")
_COL = _THEME["colors"]
INK = _COL["ink"]
GRID = _COL["grid"]
AXIS = _COL["axis"]
BASE_COLOR = _COL["base_bar"]
TUNED_COLOR = _COL["tuned_bar"]
ACCENT = _COL["accent"]
PAGE_BG = _COL["page_bg"]
HEADER_BG = _COL["header_bg"]
CODE_BG = _COL["code_bg"]
FONT = _THEME["font"]

W = _THEME["canvas"]["width"]
H = _THEME["canvas"]["height"]
Y_TICKS = _THEME["canvas"]["y_ticks"]
M = _THEME["canvas"]["margin"]
PLOT_W = W - M["left"] - M["right"]
PLOT_H = H - M["top"] - M["bottom"]


def _nice_max(v: float) -> float:
    """Round an axis maximum up to a clean value.

    Since base = 10**floor(log10(v)) gives base <= v < 10*base, the mult=10
    case always satisfies the condition, so the loop always returns.
    """
    if v <= 0:
        return 1.0
    import math

    exp = math.floor(math.log10(v))
    base = 10**exp
    for mult in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 8, 10):
        if mult * base >= v:
            return mult * base


def _axes(title: str, y_label: str, y_max: float, categories: list[str]) -> list[str]:
    s = [
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="white"/>',
        f'<text x="{M["left"]}" y="26" font-family="{FONT}" font-size="18" '
        f'font-weight="600" fill="{INK}">{html.escape(title)}</text>',
    ]
    # y gridlines + labels
    for i in range(Y_TICKS + 1):
        val = y_max * i / Y_TICKS
        y = M["top"] + PLOT_H - (val / y_max) * PLOT_H
        s.append(
            f'<line x1="{M["left"]}" y1="{y:.1f}" x2="{M["left"] + PLOT_W}" '
            f'y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        lab = f"{val:.0f}" if y_max >= 10 else f"{val:.1f}"
        s.append(
            f'<text x="{M["left"] - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="{FONT}" font-size="12" fill="{AXIS}">{lab}</text>'
        )
    # y axis label
    ylx, yly = 18, M["top"] + PLOT_H / 2
    s.append(
        f'<text x="{ylx}" y="{yly:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {ylx} {yly:.1f})" font-family="{FONT}" '
        f'font-size="12" fill="{AXIS}">{html.escape(y_label)}</text>'
    )
    return s


def _cat_labels(categories: list[str]) -> list[str]:
    s = []
    n = len(categories)
    slot = PLOT_W / n
    for i, c in enumerate(categories):
        cx = M["left"] + slot * (i + 0.5)
        s.append(
            f'<text x="{cx:.1f}" y="{M["top"] + PLOT_H + 24}" '
            f'text-anchor="middle" font-family="{FONT}" font-size="13" '
            f'font-weight="500" fill="{INK}">{html.escape(c)}</text>'
        )
    return s


def grouped_bar_svg(title, categories, series, colors, y_label, fmt) -> str:
    all_vals = [v for _, vals in series for v in vals]
    y_max = _nice_max(max(all_vals))
    s = _axes(title, y_label, y_max, categories)
    n_cat = len(categories)
    n_ser = len(series)
    slot = PLOT_W / n_cat
    group_w = slot * 0.6
    bar_w = group_w / n_ser
    for ci in range(n_cat):
        gx = M["left"] + slot * ci + (slot - group_w) / 2
        for si, (_sname, vals) in enumerate(series):
            v = vals[ci]
            bh = (v / y_max) * PLOT_H
            x = gx + si * bar_w
            y = M["top"] + PLOT_H - bh
            s.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 6:.1f}" '
                f'height="{bh:.1f}" rx="3" fill="{colors[si]}"/>'
            )
            s.append(
                f'<text x="{x + (bar_w - 6) / 2:.1f}" y="{y - 6:.1f}" '
                f'text-anchor="middle" font-family="{FONT}" font-size="12" '
                f'font-weight="600" fill="{INK}">{fmt(v)}</text>'
            )
    s += _cat_labels(categories)
    # legend
    lx = M["left"]
    for si, (sname, _) in enumerate(series):
        ox = lx + si * 150
        oy = H - 22
        s.append(
            f'<rect x="{ox}" y="{oy - 11}" width="14" height="14" rx="3" fill="{colors[si]}"/>'
        )
        s.append(
            f'<text x="{ox + 20}" y="{oy}" font-family="{FONT}" '
            f'font-size="13" fill="{INK}">{html.escape(sname)}</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}" role="img">' + "".join(s) + "</svg>"
    )


def single_bar_svg(title, categories, values, y_label, fmt, color=ACCENT) -> str:
    y_max = _nice_max(max(values))
    s = _axes(title, y_label, y_max, categories)
    n = len(categories)
    slot = PLOT_W / n
    bar_w = slot * 0.42
    for i, v in enumerate(values):
        bh = (v / y_max) * PLOT_H
        x = M["left"] + slot * (i + 0.5) - bar_w / 2
        y = M["top"] + PLOT_H - bh
        s.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" '
            f'height="{bh:.1f}" rx="3" fill="{color}"/>'
        )
        s.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" '
            f'text-anchor="middle" font-family="{FONT}" font-size="13" '
            f'font-weight="600" fill="{INK}">{fmt(v)}</text>'
        )
    s += _cat_labels(categories)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}" role="img">' + "".join(s) + "</svg>"
    )


def collect(cfg) -> list[dict]:
    out = []
    for m in cfg["models"]:
        r = C.load_model_result(m["name"])
        if r is not None:
            out.append(r)
    return out


def build(cfg) -> dict[str, str]:
    results = collect(cfg)
    if not results:
        raise SystemExit("No results found. Run train.py and evaluate.py first.")

    names = [r["name"] for r in results]
    base_ppl = [r["base_test_perplexity"] for r in results]
    tuned_ppl = [r["tuned_test_perplexity"] for r in results]
    reduction = [r["perplexity_reduction_pct"] for r in results]
    train_time = [r.get("train", {}).get("train_seconds", 0) for r in results]
    gen_tps = [r["gen_tokens_per_sec"] for r in results]

    charts = {
        "chart_perplexity": grouped_bar_svg(
            "Test perplexity: base vs fine-tuned (lower is better)",
            names,
            [("Base model", base_ppl), ("Fine-tuned", tuned_ppl)],
            [BASE_COLOR, TUNED_COLOR],
            "Perplexity",
            lambda v: f"{v:.2f}",
        ),
        "chart_reduction": single_bar_svg(
            "Perplexity reduction after fine-tuning (higher is better)",
            names,
            reduction,
            "Reduction (%)",
            lambda v: f"{v:.1f}%",
            TUNED_COLOR,
        ),
        "chart_traintime": single_bar_svg(
            "LoRA training wall time",
            names,
            train_time,
            "Seconds",
            lambda v: f"{v:.0f}s",
        ),
        "chart_throughput": single_bar_svg(
            "Generation throughput",
            names,
            gen_tps,
            "Tokens / sec",
            lambda v: f"{v:.1f}",
        ),
    }
    return charts, results


def write_html(charts: dict[str, str], results: list[dict]) -> None:
    rows = ""
    for r in results:
        t = r.get("train", {})
        rows += (
            "<tr>"
            f"<td><code>{html.escape(r['name'])}</code></td>"
            f"<td>{r['base_test_perplexity']}</td>"
            f"<td>{r['tuned_test_perplexity']}</td>"
            f"<td>{r['perplexity_reduction_pct']}%</td>"
            f"<td>{t.get('train_seconds', '-')}s</td>"
            f"<td>{t.get('mean_tokens_per_sec', '-')}</td>"
            f"<td>{r['gen_tokens_per_sec']}</td>"
            "</tr>"
        )
    charts_html = "".join(f'<div class="card">{svg}</div>' for svg in charts.values())
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>mlx-finance-lora results</title>
<style>
  body {{ font-family: {FONT}; color: {INK}; margin: 0; background: {PAGE_BG}; }}
  .wrap {{ max-width: 900px; margin: 0 auto; padding: 32px 20px 64px; }}
  h1 {{ font-size: 24px; margin: 0 0 4px; }}
  p.sub {{ color: {AXIS}; margin: 0 0 28px; }}
  .card {{ background: white; border: 1px solid {GRID}; border-radius: 10px;
           padding: 12px; margin: 0 0 22px; overflow-x: auto; }}
  .card svg {{ max-width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; background: white;
           border: 1px solid {GRID}; border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid {GRID};
            font-size: 14px; }}
  th {{ background: {HEADER_BG}; font-weight: 600; }}
  code {{ background: {CODE_BG}; padding: 1px 5px; border-radius: 4px; }}
</style></head>
<body><div class="wrap">
  <h1>Financial instruction fine-tuning: model comparison</h1>
  <p class="sub">LoRA on Apple MLX. Perplexity measured on held-out test answers.</p>
  {charts_html}
  <h2 style="font-size:18px;">Full metrics</h2>
  <table>
    <tr><th>Model</th><th>Base PPL</th><th>Tuned PPL</th><th>Reduction</th>
        <th>Train time</th><th>Train tok/s</th><th>Gen tok/s</th></tr>
    {rows}
  </table>
</div></body></html>"""
    out = C.docs_dir() / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    print(f"Wrote {out}")


def main() -> None:
    cfg = C.load_config()
    docs = C.docs_dir()
    docs.mkdir(parents=True, exist_ok=True)
    charts, results = build(cfg)
    for name, svg in charts.items():
        path = docs / f"{name}.svg"
        path.write_text(svg)
        print(f"Wrote {path}")
    write_html(charts, results)


if __name__ == "__main__":
    main()

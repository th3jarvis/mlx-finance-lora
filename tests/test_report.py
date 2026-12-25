"""Coverage for report.py: SVG rendering, dashboard build and main."""

import json
import xml.dom.minidom as minidom

import pytest

from mlx_finance_lora import compare, report
from mlx_finance_lora import slm_common as C


def _result(name, base, tuned, red, gen, train=True):
    r = {
        "name": name,
        "base_test_perplexity": base,
        "tuned_test_perplexity": tuned,
        "perplexity_reduction_pct": red,
        "gen_tokens_per_sec": gen,
        "samples": [{"prompt": "p", "reference": "r", "base": "b", "tuned": "t"}],
    }
    if train:
        r["train"] = {
            "train_seconds": 100.0,
            "mean_tokens_per_sec": 500.0,
            "lora_rank": 8,
            "num_layers": 8,
            "iters": 120,
            "batch_size": 4,
            "first_val_loss": 4.0,
            "final_val_loss": 0.3,
        }
    return r


def _seed_results(iso, names):
    vals = [(10.3, 1.5, 85.4, 64.0), (22.1, 1.4, 93.5, 32.0), (12.0, 1.6, 80.0, 50.0)]
    for name, v in zip(names, vals, strict=False):
        C.results_path(name).write_text(json.dumps(_result(name, *v)))


def test_single_bar_svg_valid_and_themed():
    svg = report.single_bar_svg("Title", ["a", "b"], [10.0, 20.0], "Y", lambda v: f"{v:.0f}")
    minidom.parseString(svg)
    assert report.ACCENT in svg and "20" in svg


def test_single_bar_small_values_use_decimal_labels():
    # y_max < 10 exercises the one-decimal axis label branch.
    svg = report.single_bar_svg("T", ["a", "b"], [0.5, 0.3], "Y", lambda v: f"{v:.2f}")
    minidom.parseString(svg)
    assert "0.4" in svg or "0.2" in svg  # fractional gridline label present


def test_grouped_bar_has_both_series():
    svg = report.grouped_bar_svg(
        "T",
        ["a"],
        [("Base", [10.0]), ("Tuned", [1.0])],
        [report.BASE_COLOR, report.TUNED_COLOR],
        "Y",
        lambda v: f"{v:.1f}",
    )
    minidom.parseString(svg)
    assert report.BASE_COLOR in svg and report.TUNED_COLOR in svg


def test_nice_max():
    assert report._nice_max(22.15) >= 22.15
    assert report._nice_max(0) == 1.0


def test_build_and_main_write_outputs(iso, monkeypatch, enabled_names):
    _seed_results(iso, enabled_names)
    monkeypatch.setattr("sys.argv", ["report.py"])
    report.main()
    for f in (
        "chart_perplexity.svg",
        "chart_reduction.svg",
        "chart_traintime.svg",
        "chart_throughput.svg",
        "report.html",
    ):
        assert (iso / "docs" / f).exists()
    html = (iso / "docs" / "report.html").read_text()
    assert enabled_names[0] in html and report.PAGE_BG in html


def test_build_without_results_raises(iso):
    with pytest.raises(SystemExit):
        report.build(C.load_config())


def test_fmt_handles_none():
    assert compare._fmt(None) == "n/a"
    assert compare._fmt(85.4, "%") == "85.4%"

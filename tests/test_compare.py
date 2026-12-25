"""Coverage for compare.py: report building, README injection, main."""

import json

from mlx_finance_lora import compare
from mlx_finance_lora import slm_common as C

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def _trained(name, with_samples=True):
    r = {
        "name": name,
        "base_test_perplexity": 10.0,
        "tuned_test_perplexity": 1.5,
        "perplexity_reduction_pct": 85.0,
        "gen_tokens_per_sec": 60.0,
        "train": {
            "train_seconds": 100.0,
            "mean_tokens_per_sec": 500.0,
            "lora_rank": 8,
            "num_layers": 8,
            "first_val_loss": 4.0,
            "final_val_loss": 0.3,
        },
        "samples": [{"prompt": "p", "reference": "r", "base": "b", "tuned": "t"}],
    }
    if not with_samples:
        r["samples"] = []
    return r


def test_build_report_covers_all_statuses(iso):
    # Synthetic registry: one trained, one enabled-but-pending, one disabled.
    cfg = {
        "models": [
            {"name": "m-trained", "repo": "r1", "enabled": True},
            {"name": "m-pending", "repo": "r2", "enabled": True},
            {"name": "m-disabled", "repo": "r3", "enabled": False},
        ]
    }
    C.results_path("m-trained").write_text(json.dumps(_trained("m-trained")))
    md = compare.build_report(cfg)
    assert "trained" in md
    assert "not yet run" in md  # m-pending
    assert "disabled" in md  # m-disabled
    assert "Sample prompt" in md  # sample block for m-trained


def test_build_report_no_sample_block(iso):
    cfg = {"models": [{"name": "m", "repo": "r", "enabled": True}]}
    C.results_path("m").write_text(json.dumps(_trained("m", with_samples=False)))
    md = compare.build_report(cfg)
    assert "trained" in md and "Sample prompt" not in md


def test_build_report_multi_seed(iso):
    cfg = {"models": [{"name": "m", "repo": "r", "enabled": True}]}
    for s, ppl, red in ((42, 4.0, 60.0), (43, 6.0, 50.0)):
        r = _trained("m")
        r["tuned_test_perplexity"] = ppl
        r["perplexity_reduction_pct"] = red
        C.results_path("m", ".json", s).write_text(json.dumps(r))
    md = compare.build_report(cfg)
    assert "×2 seeds" in md and "±" in md  # aggregated mean ± std


def test_config_summary_includes_data_size(iso, write_jsonl):
    for split in ("train", "valid", "test"):
        write_jsonl(iso / "outputs" / "data" / f"{split}.jsonl", [{"messages": []}] * 3)
    lines = compare._config_summary(C.load_config())  # real config: dataset + seeds
    text = "\n".join(lines)
    assert "finance-alpaca" in text and "train 3" in text and "Seeds: 3" in text


def test_pm_formats():
    assert compare._pm(None, 0.0, 1) == "n/a"
    assert compare._pm(5.0, 0.0, 1) == "5.0"
    assert compare._pm(5.0, 0.3, 3, "%") == "5.0 ±0.3%"


def test_inject_with_markers(iso):
    (iso / "README.md").write_text(f"head\n{START}\nOLD\n{END}\ntail\n")
    compare.inject_into_readme("NEW REPORT")
    text = (iso / "README.md").read_text()
    assert "NEW REPORT" in text and "OLD" not in text
    assert text.startswith("head") and text.rstrip().endswith("tail")


def test_inject_without_markers_is_noop(iso):
    (iso / "README.md").write_text("no markers here")
    compare.inject_into_readme("NEW")
    assert (iso / "README.md").read_text() == "no markers here"


def test_inject_missing_readme_is_safe(iso):
    compare.inject_into_readme("NEW")  # no README.md -> returns quietly


def test_main_with_results(iso, monkeypatch, enabled_names):
    for name in enabled_names:
        C.results_path(name).write_text(json.dumps(_trained(name)))
    (iso / "README.md").write_text(f"{START}\n{END}")
    monkeypatch.setattr("sys.argv", ["compare.py"])
    compare.main()
    assert (iso / "docs" / "comparison.md").exists()
    assert (iso / "docs" / "chart_perplexity.svg").exists()


def test_main_without_results_skips_charts(iso, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["compare.py"])
    compare.main()  # report.build raises SystemExit -> caught
    assert "Skipping charts" in capsys.readouterr().out
    assert (iso / "docs" / "comparison.md").exists()

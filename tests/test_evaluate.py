"""Coverage for evaluate.py using fake model/tokenizer (no downloads)."""

import math
import sys

import pytest

from mlx_finance_lora import evaluate
from mlx_finance_lora import slm_common as C


def test_read_jsonl(tmp_path, write_jsonl):
    p = tmp_path / "x.jsonl"
    write_jsonl(p, [{"a": 1}, {"a": 2}])
    assert evaluate.read_jsonl(p) == [{"a": 1}, {"a": 2}]


def test_completion_perplexity_finite(fake_lm, mk_msg):
    model, tok = fake_lm
    ex = [mk_msg("what is two plus two", "the answer is four exactly")]
    ppl = evaluate.completion_perplexity(model, tok, ex, max_examples=5)
    assert math.isfinite(ppl) and ppl > 0


def test_completion_perplexity_all_skipped_is_nan(fake_lm, mk_msg):
    model, tok = fake_lm
    ex = [mk_msg("hello there world", "")]  # empty completion -> skipped
    assert math.isnan(evaluate.completion_perplexity(model, tok, ex, 5))


def test_measure_generation(monkeypatch, fake_lm):
    model, tok = fake_lm
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: "alpha beta gamma")
    text, tps = evaluate.measure_generation(model, tok, [{"role": "user", "content": "hi"}], 10, {})
    assert text == "alpha beta gamma" and tps >= 0


def _patch_lm(monkeypatch, fake_lm):
    monkeypatch.setattr(evaluate, "load", lambda *a, **k: fake_lm)
    monkeypatch.setattr(evaluate, "generate", lambda *a, **k: "alpha beta gamma")


def test_evaluate_one_writes_results(iso, fake_lm, monkeypatch, mk_msg):
    _patch_lm(monkeypatch, fake_lm)
    cfg = C.load_config()
    cfg["eval"]["ppl_max_examples"] = 3
    cfg["eval"]["num_samples"] = 1
    entry = cfg["models"][0]
    (iso / "outputs" / "adapters" / entry["name"]).mkdir()
    test = [mk_msg("q one two", "ans three four five")] * 3
    r = evaluate.evaluate_one(entry, cfg, test)
    assert r["name"] == entry["name"]
    assert (iso / "outputs" / "results" / f"{entry['name']}.json").exists()
    assert r["perplexity_reduction_pct"] is not None


def test_evaluate_one_nan_gives_none_delta(iso, fake_lm, monkeypatch, mk_msg):
    _patch_lm(monkeypatch, fake_lm)
    cfg = C.load_config()
    cfg["eval"]["num_samples"] = 1
    entry = cfg["models"][0]
    (iso / "outputs" / "adapters" / entry["name"]).mkdir()
    test = [mk_msg("hello there world", "")]  # perplexity is nan
    r = evaluate.evaluate_one(entry, cfg, test)
    assert r["perplexity_reduction_pct"] is None


def test_evaluate_one_merges_train_json(iso, fake_lm, monkeypatch, mk_msg):
    _patch_lm(monkeypatch, fake_lm)
    cfg = C.load_config()
    cfg["eval"]["num_samples"] = 1
    entry = cfg["models"][0]
    (iso / "outputs" / "adapters" / entry["name"]).mkdir()
    C.results_path(entry["name"], "_train.json").write_text('{"train_seconds": 12}')
    r = evaluate.evaluate_one(entry, cfg, [mk_msg("a b", "c d e")])
    assert r["train"] == {"train_seconds": 12}


def test_evaluate_one_with_seed(iso, fake_lm, monkeypatch, mk_msg):
    _patch_lm(monkeypatch, fake_lm)
    cfg = C.load_config()
    cfg["eval"]["num_samples"] = 1
    entry = cfg["models"][0]
    (iso / "outputs" / "adapters" / entry["name"] / "seed42").mkdir(parents=True)
    evaluate.evaluate_one(entry, cfg, [mk_msg("a b", "c d e")], seed=42)
    assert (iso / "outputs" / "results" / f"{entry['name']}_s42.json").exists()


def test_evaluate_one_missing_adapter_raises(iso, fake_lm, monkeypatch, mk_msg):
    _patch_lm(monkeypatch, fake_lm)
    cfg = C.load_config()
    cfg["eval"]["num_samples"] = 1
    with pytest.raises(SystemExit):
        evaluate.evaluate_one(cfg["models"][0], cfg, [mk_msg("a b", "c d e")])


def test_main_runs(iso, monkeypatch, mk_msg, write_jsonl, enabled_names):
    write_jsonl(iso / "outputs" / "data" / "test.jsonl", [mk_msg("a b", "c d e")])
    calls = []
    monkeypatch.setattr(
        evaluate, "evaluate_one", lambda m, cfg, test, seed=None: calls.append(m["name"])
    )
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--model", enabled_names[0]])
    evaluate.main()
    assert calls == [enabled_names[0]]


def test_main_without_data_raises(iso, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate.py"])
    with pytest.raises(SystemExit):
        evaluate.main()

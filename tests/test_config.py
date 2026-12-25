"""Tests for config loading, validation and selection helpers."""

import copy

import pytest

from mlx_finance_lora import slm_common as C


def test_real_config_loads_and_validates():
    cfg = C.load_config()  # validates by default; raises if the file is wrong
    assert cfg["models"]
    assert cfg["train"]["lora"]["rank"] >= 1


def test_side_config_files_load():
    ranges = C.load_yaml("dataset_ranges.yaml")
    theme = C.load_yaml("report.yaml")
    assert "pe" in ranges and "eps" in ranges
    assert "colors" in theme and "canvas" in theme


def test_validate_reports_missing_sections():
    with pytest.raises(ValueError) as exc:
        C.validate_config({})
    assert "dataset" in str(exc.value) and "models" in str(exc.value)


def test_validate_reports_missing_key():
    cfg = C.load_config()
    broken = copy.deepcopy(cfg)
    del broken["eval"]["temperature"]
    with pytest.raises(ValueError) as exc:
        C.validate_config(broken)
    assert "eval.temperature" in str(exc.value)


def test_merged_train_config_applies_overrides():
    cfg = C.load_config()
    entry = {"name": "x", "repo": "r", "overrides": {"batch_size": 999}}
    merged = C.merged_train_config(cfg, entry)
    assert merged["batch_size"] == 999
    # Shared config is untouched (deep copy).
    assert cfg["train"]["batch_size"] != 999


def test_select_models():
    cfg = C.load_config()
    enabled = C.select_models(cfg, "all")
    assert all(m["enabled"] for m in enabled)
    one = C.select_models(cfg, enabled[0]["name"])
    assert len(one) == 1
    with pytest.raises(SystemExit):
        C.select_models(cfg, "does-not-exist")


def test_sampler_from_builds_processors():
    section = {"temperature": 0.0, "repetition_penalty": 1.1, "repetition_context_size": 20}
    kw = C.sampler_from(section)
    assert "sampler" in kw and "logits_processors" in kw
    assert callable(kw["sampler"])

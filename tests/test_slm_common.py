"""Branch coverage for slm_common helpers."""

import copy
import json
import os

import pytest

from mlx_finance_lora import slm_common as C

_ENV_KEYS = (
    "SLM_OFFLINE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_HUB_DISABLE_TELEMETRY",
    "TOKENIZERS_PARALLELISM",
    "REQUESTS_CA_BUNDLE",
    "SSL_CERT_FILE",
)


def _clear_env(monkeypatch):
    for k in _ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


def test_setup_hf_env_online_default_no_bundle(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    monkeypatch.setattr(C, "ROOT", tmp_path)  # no CA bundle present
    C.setup_hf_env()
    assert "HF_HUB_OFFLINE" not in os.environ  # online by default
    assert "REQUESTS_CA_BUNDLE" not in os.environ


def test_setup_hf_env_ca_bundle_picked_up(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    (tmp_path / "mac-ca-bundle.pem").write_text("dummy")  # self-contained, not the real file
    C.setup_hf_env()
    assert os.environ["REQUESTS_CA_BUNDLE"].endswith("mac-ca-bundle.pem")
    assert os.environ["SSL_CERT_FILE"].endswith("mac-ca-bundle.pem")


def test_setup_hf_env_offline_opt_in(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    monkeypatch.setenv("SLM_OFFLINE", "1")
    monkeypatch.setattr(C, "ROOT", tmp_path)  # no CA bundle here
    C.setup_hf_env()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert "REQUESTS_CA_BUNDLE" not in os.environ


def test_path_helpers(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    assert C.adapter_dir("m") == tmp_path / "outputs" / "adapters" / "m"
    assert C.results_path("m") == tmp_path / "outputs" / "results" / "m.json"
    assert C.results_path("m", "_train.json").name == "m_train.json"
    assert C.data_dir() == tmp_path / "outputs" / "data"
    assert C.fused_dir() == tmp_path / "outputs" / "fused_models"
    assert C.docs_dir() == tmp_path / "docs"


def test_load_yaml_reads_side_files():
    assert "pe" in C.load_yaml("dataset_ranges.yaml")


def test_seeded_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    assert C.adapter_dir("m", 42) == tmp_path / "outputs" / "adapters" / "m" / "seed42"
    assert C.results_path("m", ".json", 42).name == "m_s42.json"


def _result(tuned, reduction=50.0):
    return {
        "tuned_test_perplexity": tuned,
        "base_test_perplexity": 10.0,
        "perplexity_reduction_pct": reduction,
        "gen_tokens_per_sec": 30.0,
        "train": {"train_seconds": 1},
        "samples": [],
    }


def test_load_model_result_single(iso):
    C.results_path("m").write_text(json.dumps(_result(5.0)))
    r = C.load_model_result("m")
    assert r["n_seeds"] == 1 and r["tuned_std"] == 0.0 and r["tuned_test_perplexity"] == 5.0


def test_load_model_result_multi_seed(iso):
    for s, tuned in ((42, 4.0), (43, 6.0)):
        C.results_path("m", ".json", s).write_text(json.dumps(_result(tuned)))
        # A per-seed training-metrics file must NOT be counted as an eval result.
        C.results_path("m", "_train.json", s).write_text(json.dumps({"train_seconds": 1}))
    r = C.load_model_result("m")
    assert r["n_seeds"] == 2  # two eval seeds, train files ignored
    assert r["tuned_test_perplexity"] == 5.0 and r["tuned_std"] > 0


def test_load_model_result_reduction_none(iso):
    C.results_path("m", ".json", 42).write_text(json.dumps(_result(4.0, reduction=None)))
    r = C.load_model_result("m")
    assert r["perplexity_reduction_pct"] is None and r["reduction_std"] is None


def test_load_model_result_missing(iso):
    assert C.load_model_result("nope") is None


def test_select_models_none_returns_enabled():
    cfg = C.load_config()
    assert C.select_models(cfg, None) == C.select_models(cfg, "all")


def test_load_config_can_skip_validation(tmp_path):
    # A deliberately-minimal file loads when validation is disabled.
    p = tmp_path / "c.yaml"
    p.write_text("models: []\n")
    cfg = C.load_config(p, validate=False)
    assert cfg == {"models": []}


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda c: c.pop("dataset"), "missing section 'dataset'"),
        (lambda c: c["train"].pop("num_layers"), "train.num_layers is missing"),
        (lambda c: c["train"]["lora"].pop("rank"), "train.lora.rank is missing"),
        (lambda c: c.__setitem__("models", []), "at least one model"),
        (lambda c: c["models"][0].pop("repo"), "models[0].repo is missing"),
        (lambda c: c.pop("benchmark"), "benchmark.seeds"),
    ],
)
def test_validate_config_messages(mutate, expected):
    cfg = copy.deepcopy(C.load_config())
    mutate(cfg)
    with pytest.raises(ValueError) as exc:
        C.validate_config(cfg)
    assert expected in str(exc.value)

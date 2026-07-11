"""Branch coverage for slm_common helpers."""

import copy
import os

import pytest

import slm_common as C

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
    assert C.adapter_dir("m") == tmp_path / "adapters" / "m"
    assert C.results_path("m") == tmp_path / "results" / "m.json"
    assert C.results_path("m", "_train.json").name == "m_train.json"
    assert C.data_dir() == tmp_path / "data"


def test_load_yaml_reads_side_files():
    assert "pe" in C.load_yaml("dataset_ranges.yaml")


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
    ],
)
def test_validate_config_messages(mutate, expected):
    cfg = copy.deepcopy(C.load_config())
    mutate(cfg)
    with pytest.raises(ValueError) as exc:
        C.validate_config(cfg)
    assert expected in str(exc.value)

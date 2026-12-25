"""Coverage for publish.py with a fake Hugging Face API (no network)."""

import json
import sys

import pytest

from mlx_finance_lora import publish
from mlx_finance_lora import slm_common as C


class FakeApi:
    calls: list = []

    def create_repo(self, repo_id, private, exist_ok):
        FakeApi.calls.append(("create", repo_id, private))

    def upload_folder(self, folder_path, repo_id, ignore_patterns=None):
        FakeApi.calls.append(("folder", repo_id, ignore_patterns))

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id):
        FakeApi.calls.append(("file", path_in_repo, repo_id))

    def whoami(self):
        return {"name": "bha6kar"}


@pytest.fixture
def fake_hf(monkeypatch):
    FakeApi.calls = []
    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    return FakeApi


def _mk_adapter(iso, name, seed=None):
    d = iso / "outputs" / "adapters" / name
    if seed is not None:
        d = d / f"seed{seed}"
    d.mkdir(parents=True)


def test_model_card_with_and_without_results(iso, cfg):
    entry = cfg["models"][0]
    card = publish._model_card(entry["name"], "u/repo", entry, cfg)
    assert "base_model:" in card and entry["repo"] in card
    assert "Test perplexity" not in card  # no results yet

    C.results_path(entry["name"]).write_text(
        json.dumps(
            {
                "base_test_perplexity": 10.0,
                "tuned_test_perplexity": 5.0,
                "perplexity_reduction_pct": 50.0,
                "gen_tokens_per_sec": 30.0,
                "train": {},
                "samples": [],
            }
        )
    )
    assert "Test perplexity" in publish._model_card(entry["name"], "u/repo", entry, cfg)


def test_push_one_dry_run(iso, cfg):
    entry = cfg["models"][0]
    _mk_adapter(iso, entry["name"])
    repo = publish.push_one(entry, cfg, None, "bha6kar", dry_run=True)
    assert repo == f"bha6kar/{cfg['publish']['repo_prefix']}-{entry['name']}"


def test_push_one_uploads(iso, cfg, fake_hf):
    entry = cfg["models"][0]
    _mk_adapter(iso, entry["name"])
    publish.push_one(entry, cfg, None, "bha6kar", dry_run=False)
    kinds = [c[0] for c in fake_hf.calls]
    assert "create" in kinds and "folder" in kinds and "file" in kinds


def test_push_one_missing_adapter(iso, cfg):
    with pytest.raises(SystemExit):
        publish.push_one(cfg["models"][0], cfg, None, "u", dry_run=True)


def test_main_dry_run(iso, monkeypatch, enabled_names):
    for n in enabled_names:
        _mk_adapter(iso, n)
    monkeypatch.setattr(sys, "argv", ["slm-push", "--dry-run"])
    publish.main()  # no network, prints planned pushes


def test_main_real_uses_whoami(iso, monkeypatch, fake_hf, enabled_names):
    seen = []
    monkeypatch.setattr(publish, "push_one", lambda m, cfg, s, user, d: seen.append(user))
    monkeypatch.setattr(sys, "argv", ["slm-push", "--model", enabled_names[0]])
    publish.main()
    assert seen == ["bha6kar"]  # resolved via whoami


def test_main_user_override(iso, monkeypatch, enabled_names):
    seen = []
    monkeypatch.setattr(publish, "push_one", lambda m, cfg, s, user, d: seen.append(user))
    monkeypatch.setattr(sys, "argv", ["slm-push", "--model", enabled_names[0], "--user", "someorg"])
    publish.main()
    assert seen == ["someorg"]

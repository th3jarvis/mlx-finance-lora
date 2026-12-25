"""Coverage for train.py with a fake mlx_lm.lora subprocess."""

import subprocess
import sys

import pytest

from mlx_finance_lora import slm_common as C
from mlx_finance_lora import train


class FakePopen:
    def __init__(self, lines, returncode=0):
        self.stdout = iter(lines)
        self.returncode = returncode

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def wait(self):
        pass


LOG = [
    "Iter 1: Val loss 3.000, Val took 0.1s\n",
    "Iter 2: Train loss 0.500, Learning Rate 1e-4, Tokens/sec 100.0\n",
    "Iter 4: Val loss 0.400, Val took 0.1s\n",
    "Iter 4: Train loss 0.200, Learning Rate 1e-4, Tokens/sec 120.0\n",
]


def test_parse_log_extracts_values():
    m = train.parse_log("".join(LOG))
    assert m["first_val_loss"] == 3.0 and m["final_val_loss"] == 0.4
    assert m["final_train_loss"] == 0.2 and m["mean_tokens_per_sec"] == 110.0


def test_parse_log_empty():
    m = train.parse_log("nothing here")
    assert m == {
        "final_val_loss": None,
        "first_val_loss": None,
        "final_train_loss": None,
        "mean_tokens_per_sec": None,
    }


def test_write_lora_config(iso, cfg):
    # Pick a model that overrides batch_size, to exercise the override path.
    entry = next(m for m in cfg["models"] if (m.get("overrides") or {}).get("batch_size"))
    path = train.write_lora_config(entry, cfg)
    assert path.exists()
    text = path.read_text()
    assert entry["repo"] in text
    assert f"batch_size: {entry['overrides']['batch_size']}" in text


def test_train_one_success(iso, monkeypatch, cfg):
    name = cfg["models"][0]["name"]
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: FakePopen(LOG))
    m = train.train_one(cfg["models"][0], cfg)
    assert m["final_val_loss"] == 0.4
    assert (iso / "outputs" / "results" / f"{name}_train.json").exists()
    assert (iso / "outputs" / "results" / f"{name}_train.log").exists()


def test_train_one_with_seed(iso, monkeypatch, cfg):
    name = cfg["models"][0]["name"]
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: FakePopen(LOG))
    train.train_one(cfg["models"][0], cfg, seed=42)
    assert (iso / "outputs" / "adapters" / name / "seed42").exists()
    assert (iso / "outputs" / "results" / f"{name}_s42_train.json").exists()


def test_train_one_failure_raises(iso, monkeypatch, cfg):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: FakePopen([], returncode=1))
    with pytest.raises(SystemExit):
        train.train_one(cfg["models"][0], cfg)


def test_main_runs(iso, monkeypatch, write_jsonl, enabled_names):
    write_jsonl(iso / "outputs" / "data" / "train.jsonl", [{"messages": []}])
    seen = []
    monkeypatch.setattr(train, "train_one", lambda m, cfg, seed=None: seen.append(m["name"]))
    monkeypatch.setattr(sys, "argv", ["train.py", "--model", "all"])
    train.main()
    assert seen == enabled_names


def test_main_without_data_raises(iso, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"])
    with pytest.raises(SystemExit):
        train.main()


def test_main_no_models_raises(iso, monkeypatch, write_jsonl):
    write_jsonl(iso / "outputs" / "data" / "train.jsonl", [{"messages": []}])
    monkeypatch.setattr(C, "select_models", lambda cfg, name: [])
    monkeypatch.setattr(sys, "argv", ["train.py"])
    with pytest.raises(SystemExit):
        train.main()

"""Coverage for prepare_data.py (bundled, HF, fallback, splitting, caps)."""

import sys
import types

import yaml

from mlx_finance_lora import prepare_data
from mlx_finance_lora import slm_common as C


def _splits_exist(iso):
    data = iso / "outputs" / "data"
    return all((data / f"{s}.jsonl").exists() for s in ("train", "valid", "test"))


def test_main_bundled(iso, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--source", "bundled"])
    prepare_data.main()
    assert _splits_exist(iso)
    assert (iso / "outputs" / "data" / "finance_seed.jsonl").exists()


def test_main_hf_fallback_to_bundled(iso, monkeypatch):
    def boom(cfg):
        raise RuntimeError("network blocked")

    monkeypatch.setattr(prepare_data, "_load_hf", boom)
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--source", "hf"])
    prepare_data.main()
    assert _splits_exist(iso)


def test_load_hf_parsing(monkeypatch):
    rows = [
        {"instruction": "a", "input": "ctx", "output": "o"},  # kept, context joined
        {"instruction": "", "output": "x"},  # skipped (no instruction)
        {"instruction": "b", "input": "", "output": ""},  # skipped (no output)
    ]
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda repo, split: rows
    monkeypatch.setitem(sys.modules, "datasets", fake)
    out = prepare_data._load_hf(C.load_config())
    assert len(out) == 1
    assert out[0]["instruction"].startswith("a") and "ctx" in out[0]["instruction"]


def test_main_respects_max_samples(iso, tmp_path, monkeypatch):
    cfg = C.load_config()
    cfg["dataset"]["max_samples"] = 12
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(
        sys, "argv", ["prepare_data.py", "--source", "bundled", "--config", str(cfg_path)]
    )
    prepare_data.main()
    total = sum(
        len((iso / "outputs" / "data" / f"{s}.jsonl").read_text().splitlines())
        for s in ("train", "valid", "test")
    )
    assert total == 12


def test_dedup_removes_duplicates():
    rows = [{"instruction": "Q", "output": "1"}, {"instruction": "q", "output": "2"}]
    assert len(prepare_data._dedup(rows)) == 1

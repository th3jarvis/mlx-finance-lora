"""Coverage for fuse.py with a fake mlx_lm.fuse subprocess."""

import subprocess
import sys
import types

import pytest

from mlx_finance_lora import fuse


def _save_path(cmd):
    return cmd[cmd.index("--save-path") + 1]


def _fake_run_factory(returncode, write_files):
    def _run(cmd, capture_output, text, env):
        out = _save_path(cmd)
        if write_files:
            import pathlib

            (pathlib.Path(out) / "model.safetensors").write_text("w")
            (pathlib.Path(out) / "config.json").write_text("{}")
        return types.SimpleNamespace(returncode=returncode, stdout="out", stderr="err")

    return _run


def _prep_adapter(iso, name):
    (iso / "outputs" / "adapters" / name).mkdir()


def test_fuse_one_success(iso, monkeypatch, cfg):
    entry = cfg["models"][0]
    _prep_adapter(iso, entry["name"])
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(0, True))
    fuse.fuse_one(entry)
    assert (iso / "outputs" / "fused_models" / entry["name"] / "model.safetensors").exists()


def test_fuse_one_nonzero_but_written_is_ok(iso, monkeypatch, capsys, cfg):
    entry = cfg["models"][0]
    _prep_adapter(iso, entry["name"])
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(1, True))
    fuse.fuse_one(entry)
    assert "model card was not copied" in capsys.readouterr().out


def test_fuse_one_genuine_failure_raises(iso, monkeypatch, cfg):
    entry = cfg["models"][0]
    _prep_adapter(iso, entry["name"])
    monkeypatch.setattr(subprocess, "run", _fake_run_factory(1, False))
    with pytest.raises(SystemExit):
        fuse.fuse_one(entry)


def test_fuse_one_missing_adapter_raises(iso, cfg):
    with pytest.raises(SystemExit):
        fuse.fuse_one(cfg["models"][0])


def test_main_runs(iso, monkeypatch, enabled_names):
    seen = []
    monkeypatch.setattr(fuse, "fuse_one", lambda m: seen.append(m["name"]))
    monkeypatch.setattr(sys, "argv", ["fuse.py", "--model", enabled_names[0]])
    fuse.main()
    assert seen == [enabled_names[0]]

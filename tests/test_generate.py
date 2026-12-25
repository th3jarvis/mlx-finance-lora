"""Coverage for generate.py with fake model/tokenizer and mocked input."""

import sys

import pytest

from mlx_finance_lora import generate


def test_resolve_found_and_unknown(cfg, enabled_names):
    name = enabled_names[0]
    assert generate.resolve(cfg, name)["name"] == name
    with pytest.raises(SystemExit):
        generate.resolve(cfg, "nope")


def _patch(monkeypatch, fake_lm):
    monkeypatch.setattr(generate, "load", lambda *a, **k: fake_lm)
    captured = []
    monkeypatch.setattr(generate, "generate", lambda *a, **k: captured.append(k.get("prompt")))
    return captured


def test_single_prompt_with_adapter(iso, fake_lm, monkeypatch, enabled_names):
    name = enabled_names[0]
    cap = _patch(monkeypatch, fake_lm)
    (iso / "outputs" / "adapters" / name).mkdir()
    monkeypatch.setattr(sys, "argv", ["generate.py", "--model", name, "--prompt", "What is X?"])
    generate.main()
    assert len(cap) == 1


def test_single_prompt_base_flag(iso, fake_lm, monkeypatch, enabled_names):
    _patch(monkeypatch, fake_lm)
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate.py", "--model", enabled_names[0], "--base", "--prompt", "hi", "--temp", "0"],
    )
    generate.main()  # --base path, no adapter needed


def test_missing_adapter_falls_back_to_base(iso, fake_lm, monkeypatch, enabled_names):
    _patch(monkeypatch, fake_lm)  # no adapter dir created
    monkeypatch.setattr(sys, "argv", ["generate.py", "--model", enabled_names[0], "--prompt", "hi"])
    generate.main()


def test_repl_loop(iso, fake_lm, monkeypatch, enabled_names):
    name = enabled_names[0]
    cap = _patch(monkeypatch, fake_lm)
    (iso / "outputs" / "adapters" / name).mkdir()
    answers = iter(["What is a bond?", "", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    monkeypatch.setattr(sys, "argv", ["generate.py", "--model", name])
    generate.main()
    assert len(cap) == 1  # blank line skipped, one real question answered


def test_repl_eof(iso, fake_lm, monkeypatch, enabled_names):
    _patch(monkeypatch, fake_lm)
    (iso / "outputs" / "adapters" / enabled_names[0]).mkdir()

    def _raise(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", _raise)
    monkeypatch.setattr(sys, "argv", ["generate.py", "--model", enabled_names[0]])
    generate.main()  # EOFError caught -> clean exit

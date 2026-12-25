"""Shared fixtures: fake model/tokenizer and an isolated filesystem root."""

import json

import mlx.core as mx
import pytest

from mlx_finance_lora import slm_common as C


class FakeTokenizer:
    """Minimal stand-in for an mlx-lm tokenizer.

    apply_chat_template returns token ids (or a string when tokenize=False);
    encode returns one id per whitespace token.
    """

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True):
        text = " ".join(m["content"] for m in messages)
        if tokenize is False:
            return "PROMPT:" + text
        ids = list(range(1, len(text.split()) + 1))
        if add_generation_prompt:
            ids = ids + [99]  # generation marker adds one token
        return ids

    def encode(self, text):
        return list(range(len(text.split())))


class FakeModel:
    """Callable returning zero logits of shape (1, T, vocab)."""

    def __init__(self, vocab=32):
        self.vocab = vocab

    def __call__(self, inp):
        t = inp.shape[1]
        return mx.zeros((1, t, self.vocab))


@pytest.fixture
def fake_lm():
    return FakeModel(), FakeTokenizer()


@pytest.fixture
def iso(tmp_path, monkeypatch):
    """Redirect the project's data/adapters/results roots into a tmp dir.

    Config loading still reads the real configs/ (CONFIG_DIR is fixed at import).
    """
    monkeypatch.setattr(C, "ROOT", tmp_path)
    for sub in ("data", "adapters", "results", "fused_models"):
        (tmp_path / "outputs" / sub).mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    return tmp_path


@pytest.fixture
def write_jsonl():
    def _write(path, rows):
        with open(path, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    return _write


@pytest.fixture
def mk_msg():
    def _mk(user, assistant, system="You are helpful."):
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]
        }

    return _mk


@pytest.fixture
def fakes():
    """Expose the fake classes for tests that need fresh instances."""
    return FakeModel, FakeTokenizer


@pytest.fixture
def cfg():
    return C.load_config()


@pytest.fixture
def enabled_names(cfg):
    """Names of the enabled models, derived from the live config."""
    return [m["name"] for m in cfg["models"] if m.get("enabled")]

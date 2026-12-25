"""Tests for the financial dataset generation and splitting."""

import random

from mlx_finance_lora import finance_dataset
from mlx_finance_lora import slm_common as C
from mlx_finance_lora.prepare_data import _to_messages, split_examples

# Degenerate ranges (single-value) make every drawn number deterministic, so we
# can assert the exact arithmetic in the generated answers.
FIXED_RANGES = {
    "pe": {"price": [100, 100], "eps": [4.0, 4.0]},
    "gross_margin": {"revenue": [1000, 1000], "cogs_floor": 400, "cogs_headroom": 600},
    "current_ratio": {"current_assets": [800, 800], "current_liabilities": [400, 400]},
    "roe": {"net_income": [100, 100], "equity": [1000, 1000]},
    "debt_equity": {"debt": [500, 500], "equity": [1000, 1000]},
    "compound": {"principal": [1000, 1000], "rates": [10], "years": [10]},
    "eps": {"net_income": [500, 500], "shares": [100, 100]},
}


def _answers(examples):
    return " ".join(e["output"] for e in examples)


def test_arithmetic_is_correct():
    rng = random.Random(0)
    pairs = finance_dataset._numeric_examples(rng, per_type=1, ranges=FIXED_RANGES)
    text = " ".join(a for _, a in pairs)
    assert "100 / 4.0 = 25.00" in text  # P/E
    assert "800 / 400 = 2.00" in text  # current ratio
    assert "500 / 100 = $5.00 per share" in text  # EPS
    assert "1000 - 400 = 600m" in text  # gross profit
    assert "600 / 1000 = 60.0%" in text  # gross margin
    assert "500 / 1000 = 0.50" in text  # debt-to-equity


def test_count_matches_config():
    per_type = 7
    ex = finance_dataset.build_examples(seed=1, numeric_per_type=per_type, ranges=FIXED_RANGES)
    # 7 numeric templates + the curated concepts.
    assert len(ex) == 7 * per_type + len(finance_dataset.CONCEPTS)
    assert all(e["instruction"] and e["output"] for e in ex)


def test_generation_is_deterministic():
    ranges = C.load_yaml("dataset_ranges.yaml")
    a = finance_dataset.build_examples(seed=42, numeric_per_type=10, ranges=ranges)
    b = finance_dataset.build_examples(seed=42, numeric_per_type=10, ranges=ranges)
    assert a == b


def test_split_sizes_and_disjoint():
    items = [{"instruction": str(i), "output": str(i)} for i in range(100)]
    train, valid, test = split_examples(items, valid_frac=0.1, test_frac=0.1)
    assert len(test) == 10 and len(valid) == 10 and len(train) == 80
    # No overlap and full coverage.
    keys = [e["instruction"] for e in train + valid + test]
    assert len(set(keys)) == 100


def test_split_never_empty_eval():
    items = [{"instruction": str(i), "output": str(i)} for i in range(3)]
    train, valid, test = split_examples(items, valid_frac=0.1, test_frac=0.1)
    assert len(valid) >= 1 and len(test) >= 1


def test_to_messages_shape():
    m = _to_messages("Q?", "A.", "SYS")
    roles = [msg["role"] for msg in m["messages"]]
    assert roles == ["user", "assistant"]  # system folded into the user turn
    assert "SYS" in m["messages"][0]["content"] and "Q?" in m["messages"][0]["content"]
    assert m["messages"][1]["content"] == "A."

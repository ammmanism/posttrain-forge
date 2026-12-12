"""Pass@k edge cases, exact fixtures, JSON validity, latency percentiles."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from posttrain_forge.eval.pass_at_k import (
    exact_math_accuracy,
    json_schema_validity_rate,
    latency_percentiles,
    pass_at_k,
    pass_at_k_estimate,
)


def test_pass_at_k_edge_cases() -> None:
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_at_k(10, 10, 5) == 1.0
    assert pass_at_k(10, 9, 2) == 1.0  # n - c < k
    assert pass_at_k(10, 1, 0) == 0.0
    with pytest.raises(ValueError):
        pass_at_k(10, 11, 1)
    with pytest.raises(ValueError):
        pass_at_k(10, 1, 11)


def test_pass_at_k_matches_exact_comb_formula_large_n() -> None:
    n, c, k = 200, 17, 10
    exact = 1 - Fraction(math.comb(n - c, k), math.comb(n, k))
    assert pass_at_k(n, c, k) == pytest.approx(float(exact), abs=1e-12)
    assert 0.0 < pass_at_k(n, c, k) < 1.0


def test_pass_at_k_estimate() -> None:
    value = pass_at_k_estimate([10, 10], [0, 10], 5)
    assert value == pytest.approx(0.5)


def test_exact_math_accuracy() -> None:
    responses = [r"answer \boxed{0.5}", r"\boxed{3}", "#### 7", "no answer"]
    golds = ["1/2", "4", "7", "7"]
    assert exact_math_accuracy(responses, golds) == pytest.approx(0.5)


SCHEMA = {
    "type": "object",
    "required": ["name", "age"],
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
    },
    "additionalProperties": False,
}


def test_json_schema_validity_rate() -> None:
    responses = [
        '{"name": "ada", "age": 36}',
        '{"name": "ada"}',  # missing required
        '{"name": "ada", "age": "36"}',  # wrong type
        "not json",
        '{"name": "ada", "age": 36, "extra": 1}',  # additional property
    ]
    assert json_schema_validity_rate(responses, SCHEMA) == pytest.approx(0.2)


def test_latency_percentiles_exact() -> None:
    values = list(range(1, 101))  # 1..100 ms
    result = latency_percentiles(values)
    assert result.p50_ms == pytest.approx(50.5)
    assert result.p95_ms == pytest.approx(95.05)
    assert result.p99_ms == pytest.approx(99.01)
    with pytest.raises(ValueError):
        latency_percentiles([])

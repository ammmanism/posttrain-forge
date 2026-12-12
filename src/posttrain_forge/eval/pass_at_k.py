"""Unbiased Pass@k, exact math accuracy, JSON validity, latency percentiles."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from posttrain_forge.rl.rewards import extract_answer, normalize_answer


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased HumanEval estimator: 1 - C(n-c, k) / C(n, k).

    Computed as a stable product ratio (no overflow for large n).
    Returns 1.0 cleanly when n - c < k (i.e. fewer wrong samples than k).
    """
    if n <= 0 or c < 0 or c > n:
        raise ValueError(f"require 0 <= c <= n and n > 0, got n={n}, c={c}")
    if k < 0 or k > n:
        raise ValueError(f"require 0 <= k <= n, got k={k}, n={n}")
    if c == 0:
        return 0.0
    if k == 0:
        return 0.0
    if n - c < k:
        return 1.0
    ratio = 1.0
    for i in range(k):
        ratio *= (n - c - i) / (n - i)
    return 1.0 - ratio


def pass_at_k_estimate(ns: Sequence[int], cs: Sequence[int], k: int) -> float:
    """Mean pass@k over problems with (n_i, c_i) sample counts."""
    if len(ns) != len(cs) or not ns:
        raise ValueError("ns and cs must be non-empty and equally long")
    return float(np.mean([pass_at_k(int(n), int(c), k) for n, c in zip(ns, cs, strict=True)]))


def exact_math_accuracy(responses: Sequence[str], golds: Sequence[str]) -> float:
    """Fraction of responses whose extracted answer exactly matches gold."""
    if len(responses) != len(golds) or not responses:
        raise ValueError("responses and golds must be non-empty and equally long")
    correct = 0
    for response, gold in zip(responses, golds, strict=True):
        extracted = extract_answer(response)
        if extracted is not None and normalize_answer(extracted) == normalize_answer(gold):
            correct += 1
    return correct / len(responses)


def _validate_value(value: object, spec: dict[str, object]) -> bool:
    expected_type = spec.get("type")
    if expected_type == "string" and not isinstance(value, str):
        return False
    if expected_type == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
        return False
    if expected_type == "number" and not isinstance(value, int | float):
        return False
    if expected_type == "boolean" and not isinstance(value, bool):
        return False
    if expected_type == "array" and not isinstance(value, list):
        return False
    if expected_type == "object" and not isinstance(value, dict):
        return False
    enum = spec.get("enum")
    if isinstance(enum, list) and value not in enum:
        return False
    if isinstance(value, dict) and isinstance(spec.get("properties"), dict):
        return _validate_object(value, spec)
    return True


def _validate_object(value: dict[str, object], schema: dict[str, object]) -> bool:
    required = schema.get("required")
    if isinstance(required, list):
        for key in required:
            if key not in value:
                return False
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for key, spec in properties.items():
            if key in value and isinstance(spec, dict) and not _validate_value(value[key], spec):
                return False
    if schema.get("additionalProperties") is False and isinstance(properties, dict):
        extra = set(value) - set(properties)
        if extra:
            return False
    return True


def is_valid_json_for_schema(response: str, schema: dict[str, object]) -> bool:
    """True iff *response* parses as JSON and satisfies the schema subset.

    Supports: required keys, property types (string/integer/number/boolean/
    array/object), enum, nested objects, additionalProperties=False. For full
    JSON Schema, install ``jsonschema`` and swap this validator.
    """
    try:
        try:
            import jsonschema

            json.loads(response)
            jsonschema.validate(json.loads(response), schema)
            return True
        except ImportError:
            value = json.loads(response)
        return isinstance(value, dict) and _validate_object(value, schema)
    except Exception:
        return False


def json_schema_validity_rate(responses: Sequence[str], schema: dict[str, object]) -> float:
    """Fraction of responses valid against *schema* (in [0, 1])."""
    if not responses:
        raise ValueError("responses must be non-empty")
    valid = sum(1 for r in responses if is_valid_json_for_schema(r, schema))
    return valid / len(responses)


@dataclass(frozen=True)
class LatencyPercentiles:
    """P50/P95/P99 latency summary in milliseconds."""

    p50_ms: float
    p95_ms: float
    p99_ms: float


def latency_percentiles(latencies_ms: Sequence[float]) -> LatencyPercentiles:
    """Exact percentile summary with linear interpolation (numpy default)."""
    if not latencies_ms:
        raise ValueError("latencies_ms must be non-empty")
    values: np.ndarray = np.asarray(latencies_ms, dtype=np.float64)
    return LatencyPercentiles(
        p50_ms=float(np.percentile(values, 50)),
        p95_ms=float(np.percentile(values, 95)),
        p99_ms=float(np.percentile(values, 99)),
    )


def percentile(value_index_fraction: float, latencies_ms: Sequence[float]) -> float:
    """Single exact percentile helper."""
    return float(
        np.percentile(np.asarray(latencies_ms, dtype=np.float64), value_index_fraction * 100)
    )


__all__ = [
    "LatencyPercentiles",
    "exact_math_accuracy",
    "is_valid_json_for_schema",
    "json_schema_validity_rate",
    "latency_percentiles",
    "pass_at_k",
    "pass_at_k_estimate",
    "percentile",
]

"""McNemar exactness, bootstrap CI, and the four-invariant gate."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest

from posttrain_forge.eval.stats_gate import (
    evaluate_promotion_gate,
    mcnemar_exact,
    paired_bootstrap_ci,
)


def genuine_win(n_both_correct: int = 90, b: int = 20, c: int = 50, both_wrong: int = 40):
    baseline = np.array([1] * n_both_correct + [1] * b + [0] * c + [0] * both_wrong)
    candidate = np.array([1] * n_both_correct + [0] * b + [1] * c + [0] * both_wrong)
    return baseline, candidate


def test_mcnemar_exact_matches_hand_checked_binomial() -> None:
    baseline, candidate = genuine_win()
    result = mcnemar_exact(baseline, candidate)
    assert (result.b, result.c) == (20, 50)
    expected = float(binomtest(50, 70, 0.5, alternative="two-sided").pvalue)
    assert result.p_value == pytest.approx(expected)
    assert result.p_value < 0.05


def test_mcnemar_no_discordant_pairs() -> None:
    outcomes = np.array([1, 0, 1, 0])
    result = mcnemar_exact(outcomes, outcomes)
    assert result.p_value == 1.0


def test_paired_bootstrap_ci_genuine_win() -> None:
    baseline, candidate = genuine_win()
    low, high = paired_bootstrap_ci(baseline, candidate, n_resamples=10_000, seed=0)
    assert low > 0
    assert high > low
    repeat = paired_bootstrap_ci(baseline, candidate, n_resamples=10_000, seed=0)
    assert (low, high) == repeat  # fixed seed determinism


def _gate_kwargs(**overrides: object) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "baseline_json_validity_pct": 96.0,
        "candidate_json_validity_pct": 97.5,
        "candidate_p99_latency_ms": 180.0,
        "slo_p99_ms": 500.0,
        "n_resamples": 2000,
        "seed": 0,
    }
    kwargs.update(overrides)
    return kwargs


def test_gate_approves_genuine_significant_win() -> None:
    baseline, candidate = genuine_win()
    decision = evaluate_promotion_gate(baseline, candidate, **_gate_kwargs())  # type: ignore[arg-type]
    assert decision.approved is True
    assert decision.reasons == []
    assert decision.delta == pytest.approx(0.15)
    assert decision.ci_low > 0
    assert decision.mcnemar_p < 0.05


def test_gate_rejects_noisy_nonsignificant_gain() -> None:
    baseline = np.array([1] * 50 + [1] * 48 + [0] * 52 + [0] * 50)
    candidate = np.array([1] * 50 + [0] * 48 + [1] * 52 + [0] * 50)
    decision = evaluate_promotion_gate(baseline, candidate, **_gate_kwargs())  # type: ignore[arg-type]
    assert decision.approved is False
    assert decision.mcnemar_p > 0.05
    assert "mcnemar_p>=0.05" in decision.reasons
    assert "bootstrap_ci_low<=0" in decision.reasons


def test_gate_rejects_p99_latency_slo_violation() -> None:
    baseline, candidate = genuine_win()
    decision = evaluate_promotion_gate(
        baseline,
        candidate,
        **_gate_kwargs(candidate_p99_latency_ms=900.0),  # type: ignore[arg-type]
    )
    assert decision.approved is False
    assert decision.reasons == ["p99_latency_slo_violation"]


def test_gate_rejects_json_validity_regression() -> None:
    baseline, candidate = genuine_win()
    decision = evaluate_promotion_gate(
        baseline,
        candidate,
        **_gate_kwargs(candidate_json_validity_pct=90.0),  # type: ignore[arg-type]
    )
    assert decision.approved is False
    assert "json_schema_validity_regressed" in decision.reasons

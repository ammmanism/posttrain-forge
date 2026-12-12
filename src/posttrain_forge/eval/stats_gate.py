"""Paired bootstrap CI, exact McNemar test, and the 4-invariant promotion gate."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _as_binary(outcomes: object, name: str) -> np.ndarray:
    values = np.asarray(outcomes, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.isin(values, [0.0, 1.0]).all():
        raise ValueError(f"{name} must contain only 0/1 outcomes")
    return values


def paired_bootstrap_ci(
    baseline_outcomes: object,
    candidate_outcomes: object,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Paired bootstrap 95% CI for accuracy delta (cand - base), fixed seed."""
    baseline = _as_binary(baseline_outcomes, "baseline_outcomes")
    candidate = _as_binary(candidate_outcomes, "candidate_outcomes")
    if baseline.shape != candidate.shape:
        raise ValueError("baseline and candidate outcomes must be paired (equal length)")
    deltas = candidate - baseline
    n = deltas.size
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_resamples, n))
    means = deltas[indices].mean(axis=1)
    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    return float(np.percentile(means, low_q)), float(np.percentile(means, high_q))


@dataclass(frozen=True)
class McNemarResult:
    """Discordant-pair counts and exact two-sided McNemar p-value."""

    b: int  # baseline correct, candidate wrong
    c: int  # baseline wrong, candidate correct
    p_value: float


def mcnemar_exact(baseline_outcomes: object, candidate_outcomes: object) -> McNemarResult:
    """Exact two-sided McNemar via scipy binomtest on discordant pairs."""
    from scipy.stats import binomtest

    baseline = _as_binary(baseline_outcomes, "baseline_outcomes")
    candidate = _as_binary(candidate_outcomes, "candidate_outcomes")
    if baseline.shape != candidate.shape:
        raise ValueError("baseline and candidate outcomes must be paired (equal length)")
    b = int(((baseline == 1) & (candidate == 0)).sum())
    c = int(((baseline == 0) & (candidate == 1)).sum())
    n = b + c
    if n == 0:
        return McNemarResult(b=b, c=c, p_value=1.0)
    p_value = float(binomtest(c, n, 0.5, alternative="two-sided").pvalue)
    return McNemarResult(b=b, c=c, p_value=p_value)


@dataclass
class GateDecision:
    """Outcome of the four-invariant promotion gate."""

    approved: bool
    delta: float
    ci_low: float
    ci_high: float
    mcnemar_p: float
    baseline_accuracy: float
    candidate_accuracy: float
    reasons: list[str] = field(default_factory=list)


def evaluate_promotion_gate(
    baseline_outcomes: object,
    candidate_outcomes: object,
    *,
    baseline_json_validity_pct: float,
    candidate_json_validity_pct: float,
    candidate_p99_latency_ms: float,
    slo_p99_ms: float,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> GateDecision:
    """Require ALL FOUR invariants; collect every failure reason.

    1) delta > 0 AND bootstrap 95% CI lower bound > 0
    2) McNemar exact p < 0.05
    3) candidate JSON validity >= baseline JSON validity
    4) candidate P99 latency <= SLO budget
    """
    baseline = _as_binary(baseline_outcomes, "baseline_outcomes")
    candidate = _as_binary(candidate_outcomes, "candidate_outcomes")
    if baseline.shape != candidate.shape:
        raise ValueError("baseline and candidate outcomes must be paired (equal length)")
    baseline_acc = float(baseline.mean())
    candidate_acc = float(candidate.mean())
    delta = candidate_acc - baseline_acc
    ci_low, ci_high = paired_bootstrap_ci(baseline, candidate, n_resamples=n_resamples, seed=seed)
    mcnemar = mcnemar_exact(baseline, candidate)
    reasons: list[str] = []
    if delta <= 0:
        reasons.append("accuracy_delta<=0")
    if ci_low <= 0:
        reasons.append("bootstrap_ci_low<=0")
    if mcnemar.p_value >= 0.05:
        reasons.append("mcnemar_p>=0.05")
    if candidate_json_validity_pct < baseline_json_validity_pct:
        reasons.append("json_schema_validity_regressed")
    if candidate_p99_latency_ms > slo_p99_ms:
        reasons.append("p99_latency_slo_violation")
    return GateDecision(
        approved=len(reasons) == 0,
        delta=delta,
        ci_low=ci_low,
        ci_high=ci_high,
        mcnemar_p=mcnemar.p_value,
        baseline_accuracy=baseline_acc,
        candidate_accuracy=candidate_acc,
        reasons=reasons,
    )

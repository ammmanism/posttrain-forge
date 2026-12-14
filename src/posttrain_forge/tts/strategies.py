"""Test-time compute strategies over sampled candidate pools.

Four composable exploitation strategies at any budget N: oracle upper bound
(Pass@N ceiling), self-consistency majority vote over canonicalized answers,
Best-of-N with a pluggable scorer (verifiable execution or noisy reward
model), and candidate fusion (structured synthesis over the top-m set).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from posttrain_forge.rl.rewards import extract_answer, normalize_answer

Scorer = Callable[[str, str], float]  # (prompt, candidate_text) -> score


@dataclass(frozen=True)
class Candidate:
    """One sampled completion with ground-truth correctness (bench/tests)."""

    text: str
    correct: bool = False


def canonical_answer(text: str) -> str:
    """Canonical form for clustering: math normalization or sorted JSON keys."""
    extracted = extract_answer(text)
    raw = extracted if extracted is not None else text.strip()
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"))
    return normalize_answer(raw)


def _representative(candidates: Sequence[Candidate], canonical: str) -> Candidate:
    for candidate in candidates:
        if canonical_answer(candidate.text) == canonical:
            return candidate
    return candidates[0]  # pragma: no cover - canonical came from the pool


def oracle_select(candidates: Sequence[Candidate]) -> Candidate | None:
    """First correct candidate, else None (defines the Pass@N ceiling)."""
    for candidate in candidates:
        if candidate.correct:
            return candidate
    return None


def majority_vote(candidates: Sequence[Candidate]) -> Candidate:
    """Self-consistency: candidate whose canonical answer is modal.

    Ties break toward the cluster containing the earliest candidate.
    """
    if not candidates:
        raise ValueError("at least one candidate is required")
    counts = Counter(canonical_answer(c.text) for c in candidates)
    best_count = max(counts.values())
    for candidate in candidates:
        if counts[canonical_answer(candidate.text)] == best_count:
            return candidate
    return candidates[0]  # pragma: no cover - unreachable


def best_of_n(candidates: Sequence[Candidate], prompt: str, scorer: Scorer) -> Candidate:
    """Argmax scorer candidate (first wins ties — deterministic)."""
    if not candidates:
        raise ValueError("at least one candidate is required")
    return max(candidates, key=lambda c: scorer(prompt, c.text))


def _numeric_value(canonical: str) -> float | None:
    try:
        from fractions import Fraction

        return float(Fraction(canonical))
    except (ValueError, ZeroDivisionError):
        return None


def fuse_candidates(
    candidates: Sequence[Candidate],
    prompt: str,
    scorer: Scorer,
    *,
    top_m: int = 3,
) -> str:
    """Structured fusion over the top-m candidates by scorer.

    Clusters the top-m by canonical answer; numeric clusters fuse to their
    median (a synthesized answer that may not be in the pool), JSON objects
    fuse per-key by majority, otherwise the winning cluster's text is used.
    """
    if not candidates:
        raise ValueError("at least one candidate is required")
    ranked = sorted(candidates, key=lambda c: scorer(prompt, c.text), reverse=True)[:top_m]
    if len(ranked) == 1:
        return ranked[0].text
    canonicals = [canonical_answer(c.text) for c in ranked]
    # JSON fusion: majority value per key among dict candidates.
    dicts: list[dict[str, object]] = []
    for canonical in canonicals:
        try:
            parsed = json.loads(canonical)
        except (json.JSONDecodeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            dicts.append(parsed)
    if len(dicts) >= 2:
        keys = sorted({key for d in dicts for key in d})
        fused: dict[str, object] = {}
        for key in keys:
            values = [json.dumps(d[key], sort_keys=True) for d in dicts if key in d]
            modal = Counter(values).most_common(1)[0][0]
            fused[key] = json.loads(modal)
        return json.dumps(fused, sort_keys=True)
    # Numeric fusion: median of distinct numeric canonical values in top-m.
    # With an even count the "median" would average two disagreeing answers
    # into a value nobody proposed, so fall back to the top-scorer instead.
    numeric = [value for c in canonicals if (value := _numeric_value(c)) is not None]
    if len(numeric) >= 2 and len(numeric) == len(canonicals):
        if len(numeric) % 2 == 0:
            return ranked[0].text
        ordered = sorted(numeric)
        median = ordered[len(ordered) // 2]
        text_value = str(int(median)) if float(median).is_integer() else str(median)
        return f"\\boxed{{{text_value}}}"
    # Fallback: modal cluster representative.
    counts = Counter(canonicals)
    modal = max(canonicals, key=lambda c: counts[c])
    return _representative(list(ranked), modal).text


def make_verifiable_scorer(gold: str) -> Scorer:
    """Exact execution scorer for math (sandbox scorer in rl.rewards for code)."""
    from posttrain_forge.rl.rewards import score_math_response

    def scorer(prompt: str, candidate: str) -> float:
        del prompt
        return score_math_response(candidate, gold).reward

    return scorer


def evaluate_strategies(
    pools: Sequence[Sequence[Candidate]],
    golds: Sequence[str],
    scorer: Scorer,
) -> dict[str, float]:
    """Accuracy (%) of oracle / majority / BoN / fusion on candidate pools."""
    if len(pools) != len(golds) or not pools:
        raise ValueError("pools and golds must be non-empty and equally long")

    def _is_correct(prompt_idx: int, chosen_text: str) -> bool:
        return canonical_answer(chosen_text) == canonical_answer(golds[prompt_idx])

    results: dict[str, float] = {}
    oracle_hits = 0
    majority_hits = 0
    bon_hits = 0
    fusion_hits = 0
    for idx, pool in enumerate(pools):
        prompt = f"prompt-{idx}"
        if oracle_select(pool) is not None:
            oracle_hits += 1
        if _is_correct(idx, majority_vote(pool).text):
            majority_hits += 1
        if _is_correct(idx, best_of_n(pool, prompt, scorer).text):
            bon_hits += 1
        if _is_correct(idx, fuse_candidates(pool, prompt, scorer)):
            fusion_hits += 1
    n = len(pools)
    results["oracle"] = 100.0 * oracle_hits / n
    results["majority_vote"] = 100.0 * majority_hits / n
    results["best_of_n"] = 100.0 * bon_hits / n
    results["fusion"] = 100.0 * fusion_hits / n
    return results


__all__ = [
    "Candidate",
    "Scorer",
    "best_of_n",
    "canonical_answer",
    "evaluate_strategies",
    "fuse_candidates",
    "majority_vote",
    "make_verifiable_scorer",
    "oracle_select",
]

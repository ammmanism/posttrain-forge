"""Verified Rejection Sampling Fine-Tuning (RFT) dataset generation.

Sample K candidates per prompt, keep only verifier-passing solutions as SFT
data, optionally pair a passing vs failing rollout into a preference pair,
and stamp full provenance on every survivor. Items with no verified pass
emit a structured :class:`RejectedSample` (zero silent drops).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from posttrain_forge.curation.schema import REASON_RFT_NO_PASS, DataSample, RejectedSample
from posttrain_forge.rl.rewards import evaluate_candidate, score_math_response

Sampler = Callable[[str], list[str]]
Verifier = Callable[[str, str], tuple[bool, float]]  # (prompt, candidate) -> (verified, score)


def math_verifier(gold: str) -> Verifier:
    """Verifier backed by the exact math checker (correct == verified)."""

    def verify(prompt: str, candidate: str) -> tuple[bool, float]:
        del prompt
        result = score_math_response(candidate, gold)
        return result.correct, result.reward

    return verify


def code_verifier(test_snippets: Sequence[str]) -> Verifier:
    """Verifier backed by the AST-sandboxed unit-test runner (pass == 1.0)."""

    def verify(prompt: str, candidate: str) -> tuple[bool, float]:
        del prompt
        score = evaluate_candidate(candidate, list(test_snippets))
        return score >= 1.0, score

    return verify


@dataclass(frozen=True)
class RFTItem:
    """One prompt to sample from, with its verifier inputs."""

    id: str
    prompt: str
    gold: str | None = None
    test_snippets: tuple[str, ...] = ()


@dataclass
class RFTResult:
    """RFT outputs plus candidate-level accounting stats."""

    sft_samples: list[DataSample] = field(default_factory=list)
    preference_samples: list[DataSample] = field(default_factory=list)
    rejected: list[RejectedSample] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)


def build_rft_dataset(
    items: Sequence[RFTItem],
    sampler: Sampler,
    verifier_for_item: Callable[[RFTItem], Verifier],
    *,
    emit_pairs: bool = True,
    stage: str = "rft",
) -> RFTResult:
    """Sample, verify, and export SFT (+ preference pairs) with provenance."""
    result = RFTResult(
        stats={
            "items": 0,
            "candidates_total": 0,
            "verified_passing": 0,
            "failing_candidates": 0,
            "items_with_pass": 0,
            "items_without_pass": 0,
        }
    )
    for item in items:
        result.stats["items"] += 1
        candidates = sampler(item.prompt)
        verify = verifier_for_item(item)
        scored: list[tuple[str, bool, float]] = []
        for candidate in candidates:
            verified, score = verify(item.prompt, candidate)
            scored.append((candidate, verified, round(float(score), 4)))
        result.stats["candidates_total"] += len(scored)
        passing = [(text, score) for text, ok, score in scored if ok]
        failing = [(text, score) for text, ok, score in scored if not ok]
        result.stats["verified_passing"] += len(passing)
        result.stats["failing_candidates"] += len(failing)
        if not passing:
            result.stats["items_without_pass"] += 1
            scores = ", ".join(f"{s:.2f}" for _, _, s in scored)
            result.rejected.append(
                RejectedSample(
                    sample_id=item.id,
                    stage=stage,
                    reason_code=REASON_RFT_NO_PASS,
                    detail=f"0/{len(scored)} candidates verified (scores: {scores})",
                )
            )
            continue
        result.stats["items_with_pass"] += 1
        for index, (text, score) in enumerate(passing):
            result.sft_samples.append(
                DataSample(
                    id=f"{item.id}-rft{index}",
                    task_type="sft",
                    prompt=item.prompt,
                    response=text,
                    provenance_chain=[
                        {"stage": "rft_sample", "candidate_index": index, "k": len(scored)},
                        {"stage": "rft_verify", "verified": True, "score": score},
                    ],
                )
            )
        if emit_pairs and failing:
            chosen_text, chosen_score = passing[0]
            rejected_text, rejected_score = failing[0]
            result.preference_samples.append(
                DataSample(
                    id=f"{item.id}-pref",
                    task_type="preference",
                    prompt=item.prompt,
                    chosen=chosen_text,
                    rejected=rejected_text,
                    provenance_chain=[
                        {
                            "stage": "rft_pair",
                            "chosen_score": chosen_score,
                            "rejected_score": rejected_score,
                        }
                    ],
                )
            )
    return result

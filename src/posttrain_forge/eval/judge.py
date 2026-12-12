"""Position-swap debiased pairwise/rubric judge + Cohen's kappa validation.

Every pairwise comparison is run twice, (A, B) and (B, A); inconsistent
flips resolve to ties (mandatory debiasing) and the flip rate is logged.
Judge quality itself is gated on Cohen's kappa vs golden labels (kappa < 0.70
fails validation). Ships a deterministic offline mock judge for CPU CI and
an OpenAI-compatible HTTP judge client.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

VerdictWord = Literal["first", "second", "tie"]
Winner = Literal["A", "B", "tie"]


class JudgeValidationError(ValueError):
    """Raised when a judge's agreement with golden labels is below threshold."""


@dataclass(frozen=True)
class PairwiseVerdict:
    """Debiased outcome for one (A, B) pair."""

    winner: Winner
    position_flipped: bool
    raw_first: VerdictWord
    raw_second: VerdictWord


@dataclass(frozen=True)
class DebiasReport:
    """Aggregate debiasing telemetry over evaluated pairs."""

    verdicts: list[PairwiseVerdict]
    position_flip_rate: float


class MockRubricJudge:
    """Deterministic offline judge: keyword-coverage rubric scoring.

    ``position_bias`` adds a constant score advantage to whichever response
    is presented FIRST, letting tests reproduce position bias/fliips.
    """

    def __init__(
        self,
        quality_keywords: Sequence[str] | None = None,
        *,
        position_bias: float = 0.0,
    ) -> None:
        self.keywords = [k.lower() for k in (quality_keywords or [])]
        self.position_bias = float(position_bias)

    def score_response(self, response: str) -> float:
        text = response.lower()
        hits = sum(1 for kw in self.keywords if kw in text)
        return float(hits) + 0.01 * min(len(response.split()), 50)

    def compare(self, prompt: str, first: str, second: str) -> VerdictWord:
        del prompt
        first_score = self.score_response(first) + self.position_bias
        second_score = self.score_response(second)
        if abs(first_score - second_score) < 1e-9:
            return "tie"
        return "first" if first_score > second_score else "second"


def parse_judge_letter(content: str) -> VerdictWord:
    """Parse an HTTP judge reply (A/B/tie, first/second) into a verdict."""
    upper = content.upper()
    for token in ("FIRST", "SECOND", "TIE", " A ", " B "):
        if token.strip() == "A" and " A" in upper:
            return "first"
        if token.strip() == "B" and " B" in upper:
            return "second"
    stripped = upper.strip()
    if stripped.startswith("A"):
        return "first"
    if stripped.startswith("B"):
        return "second"
    if stripped.startswith("TIE"):
        return "tie"
    return "tie"


class OpenAICompatibleJudge:
    """Chat-completions judge client (urllib; no extra deps)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout_sec = timeout_sec

    def _post(self, payload: dict[str, object]) -> str:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
            data = json.loads(response.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])

    def compare(self, prompt: str, first: str, second: str) -> VerdictWord:
        instruction = (
            "Compare the two responses to the request. Reply with exactly one "
            "word: A if the first response is better, B if the second is "
            "better, or TIE.\n"
            f"Request:\n{prompt}\n\nResponse A:\n{first}\n\nResponse B:\n{second}"
        )
        content = self._post(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": instruction}],
                "temperature": 0.0,
            }
        )
        return parse_judge_letter(content)


JudgeFn = Callable[[str, str, str], VerdictWord]


def debiased_compare(
    judge: MockRubricJudge | OpenAICompatibleJudge | JudgeFn,
    prompt: str,
    response_a: str,
    response_b: str,
) -> PairwiseVerdict:
    """Run (A, B) and (B, A); inconsistent flips resolve to a tie."""
    compare = judge.compare if hasattr(judge, "compare") else judge
    first_pass = compare(prompt, response_a, response_b)
    second_pass = compare(prompt, response_b, response_a)

    def to_winner(verdict: VerdictWord, swapped: bool) -> Winner:
        if verdict == "tie":
            return "tie"
        first_wins = verdict == "first"
        if swapped:
            return "B" if first_wins else "A"
        return "A" if first_wins else "B"

    winner_first = to_winner(first_pass, swapped=False)
    winner_second = to_winner(second_pass, swapped=True)
    flipped = winner_first != winner_second
    winner: Winner = "tie" if flipped else winner_first
    return PairwiseVerdict(
        winner=winner, position_flipped=flipped, raw_first=first_pass, raw_second=second_pass
    )


def evaluate_position_swap(
    judge: MockRubricJudge | OpenAICompatibleJudge | JudgeFn,
    pairs: Sequence[tuple[str, str, str]],
) -> DebiasReport:
    """Debias-test a judge over (prompt, A, B) triples; log the flip rate."""
    verdicts = [debiased_compare(judge, prompt, a, b) for prompt, a, b in pairs]
    flip_rate = sum(v.position_flipped for v in verdicts) / len(verdicts) if verdicts else 0.0
    return DebiasReport(verdicts=verdicts, position_flip_rate=float(flip_rate))


def cohens_kappa(y_true: Sequence[object], y_pred: Sequence[object]) -> float:
    """Exact Cohen's kappa from the confusion-matrix marginals."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equally long")
    n = len(y_true)
    labels = set(y_true) | set(y_pred)
    agreements = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p)
    p_o = agreements / n
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    p_e = sum((true_counts[lab] / n) * (pred_counts[lab] / n) for lab in labels)
    if p_e == 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def validate_judge(
    y_golden: Sequence[object],
    y_judge: Sequence[object],
    *,
    min_kappa: float = 0.70,
) -> float:
    """Return kappa vs golden labels; fail validation below ``min_kappa``."""
    kappa = cohens_kappa(y_golden, y_judge)
    if kappa < min_kappa:
        raise JudgeValidationError(
            f"judge kappa {kappa:.4f} < required {min_kappa:.2f} vs golden labels"
        )
    return kappa


def rubric_scores(judge: MockRubricJudge, responses: Mapping[str, str]) -> dict[str, float]:
    """Rubric-average scores keyed by response name (deterministic mock)."""
    return {name: judge.score_response(text) for name, text in responses.items()}


__all__ = [
    "DebiasReport",
    "JudgeFn",
    "JudgeValidationError",
    "MockRubricJudge",
    "OpenAICompatibleJudge",
    "PairwiseVerdict",
    "cohens_kappa",
    "debiased_compare",
    "evaluate_position_swap",
    "parse_judge_letter",
    "rubric_scores",
    "validate_judge",
]

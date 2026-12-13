"""Eval decontamination guard: 13-gram overlap + normalized substring scan."""

from __future__ import annotations

import re
from collections.abc import Sequence

from posttrain_forge.curation.schema import REASON_CONTAMINATION, DataSample, RejectedSample

_MIN_SUBSTRING_CHARS = 40


def normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize_text(text: str) -> str:
    return " ".join(normalize_tokens(text))


def ngrams(tokens: Sequence[str], n: int = 13) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


class Decontaminator:
    """Rejects samples overlapping held-out eval data (13-gram / substring)."""

    def __init__(self, eval_texts: Sequence[str]) -> None:
        self.eval_texts = list(eval_texts)
        self._eval_ngrams: set[tuple[str, ...]] = set()
        self._eval_normalized: list[str] = []
        for text in self.eval_texts:
            tokens = normalize_tokens(text)
            self._eval_ngrams.update(ngrams(tokens, 13))
            normalized = " ".join(tokens)
            if len(normalized) >= _MIN_SUBSTRING_CHARS:
                self._eval_normalized.append(normalized)

    def find_contamination(self, sample: DataSample) -> str | None:
        """Return a detail string if the sample overlaps eval data, else None."""
        for field_name, text in (
            ("prompt", sample.prompt),
            ("response", sample.response or ""),
            ("chosen", sample.chosen or ""),
        ):
            if not text:
                continue
            tokens = normalize_tokens(text)
            overlap = ngrams(tokens, 13) & self._eval_ngrams
            if overlap:
                example = " ".join(sorted(overlap)[0])
                return f"{field_name} shares 13-gram with eval set: {example!r}"
            normalized = " ".join(tokens)
            for eval_text in self._eval_normalized:
                if eval_text in normalized:
                    return f"{field_name} contains normalized eval substring"
        return None

    def filter(
        self, samples: list[DataSample], stage: str = "decontamination"
    ) -> tuple[list[DataSample], list[RejectedSample], float]:
        """Split samples into (kept, rejected, contamination_rate)."""
        kept: list[DataSample] = []
        rejected: list[RejectedSample] = []
        for sample in samples:
            detail = self.find_contamination(sample)
            if detail is None:
                kept.append(sample.with_provenance(stage, result="kept"))
            else:
                rejected.append(
                    RejectedSample(
                        sample_id=sample.id,
                        stage=stage,
                        reason_code=REASON_CONTAMINATION,
                        detail=detail,
                    )
                )
        rate = len(rejected) / len(samples) if samples else 0.0
        return kept, rejected, rate

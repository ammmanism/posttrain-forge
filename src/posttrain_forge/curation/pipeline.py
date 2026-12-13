"""Lexical hygiene, exact dedup, MinHash-LSH dedup, and the curation funnel.

Zero-silent-drop invariant: every stage returns (kept, rejected) and the
pipeline asserts kept + rejected == input at each stage. MinHash uses pure
NumPy universal hashing (no external C/Spark deps); LSH banding proposes
candidates and exact Jaccard on shingles decides.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from posttrain_forge.curation.decontaminate import Decontaminator
from posttrain_forge.curation.schema import (
    REASON_EMPTY,
    REASON_EXACT_DUP,
    REASON_MALFORMED,
    REASON_NEAR_DUP,
    REASON_REPETITIVE,
    REASON_TRUNCATED,
    DataSample,
    RejectedSample,
)

_WORD_RE = re.compile(r"\S+")


def tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def shingles(tokens: Sequence[str], k: int = 3) -> set[str]:
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _normalized_key(sample: DataSample) -> str:
    return " ".join(tokenize(sample.prompt + " " + (sample.response or sample.chosen or "")))


def _hygiene_reason(sample: DataSample) -> tuple[str, str] | None:
    """Return (reason_code, detail) for the first hygiene violation, if any."""
    body = sample.response if sample.response is not None else sample.chosen
    if body is None or not body.strip():
        return REASON_EMPTY, "empty assistant response"
    # Repetitive n-gram loops: any 4-gram occurring >= 3 times.
    words = tokenize(body)
    if len(words) >= 12:
        grams = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
        worst, count = grams.most_common(1)[0]
        if count >= 3:
            return REASON_REPETITIVE, f"4-gram repeated {count}x: {' '.join(worst)!r}"
    stripped = body.strip()
    # Malformed JSON-looking payloads.
    if stripped.startswith(("{", "[")):
        try:
            json.loads(stripped)
        except (json.JSONDecodeError, ValueError) as exc:
            return REASON_MALFORMED, f"invalid JSON: {exc}"
    # Malformed math tags: unbalanced \boxed{ braces.
    if body.count("\\boxed{") != body.count("}"):
        # crude balance check sufficient for curation hygiene
        depth = 0
        balanced = True
        for ch in body:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    balanced = False
                    break
        if not balanced or depth != 0:
            return REASON_MALFORMED, "unbalanced braces in math tags"
    # Truncated: odd code fences or explicit ellipsis cut-off.
    if body.count("```") % 2 == 1:
        return REASON_TRUNCATED, "unclosed code fence"
    if stripped.endswith("...") or body.rstrip().endswith("…"):
        return REASON_TRUNCATED, "ends with ellipsis cut-off marker"
    return None


def hygiene_filter(
    samples: list[DataSample], stage: str = "hygiene"
) -> tuple[list[DataSample], list[RejectedSample]]:
    kept: list[DataSample] = []
    rejected: list[RejectedSample] = []
    for sample in samples:
        problem = _hygiene_reason(sample)
        if problem is None:
            kept.append(sample.with_provenance(stage, result="kept"))
        else:
            reason, detail = problem
            rejected.append(RejectedSample(sample.id, stage, reason, detail))
    return kept, rejected


def exact_dedup(
    samples: list[DataSample], stage: str = "exact_dedup"
) -> tuple[list[DataSample], list[RejectedSample]]:
    seen: dict[str, str] = {}
    kept: list[DataSample] = []
    rejected: list[RejectedSample] = []
    for sample in samples:
        digest = hashlib.sha256(_normalized_key(sample).encode("utf-8")).hexdigest()
        if digest in seen:
            rejected.append(
                RejectedSample(
                    sample.id, stage, REASON_EXACT_DUP, f"exact duplicate of {seen[digest]}"
                )
            )
        else:
            seen[digest] = sample.id
            kept.append(sample.with_provenance(stage, result="kept", sha256=digest[:12]))
    return kept, rejected


class MinHashLSH:
    """Pure-NumPy MinHash signatures + LSH banding for near-duplicate search."""

    def __init__(
        self,
        *,
        num_perm: int = 64,
        bands: int = 16,
        threshold: float = 0.85,
        seed: int = 42,
        shingle_k: int = 3,
    ) -> None:
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.threshold = threshold
        self.shingle_k = shingle_k
        rng = np.random.RandomState(seed)  # deterministic across runs/machines
        self._a = rng.randint(1, 2**31 - 1, size=num_perm).astype(np.int64)
        self._b = rng.randint(0, 2**31 - 1, size=num_perm).astype(np.int64)
        self._prime = (1 << 61) - 1

    def signature(self, shingle_set: set[str]) -> np.ndarray:
        if not shingle_set:
            return np.full(self.num_perm, self._prime, dtype=np.int64)
        hashes = np.array(
            [
                int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little")
                % self._prime
                for s in sorted(shingle_set)
            ],
            dtype=np.int64,
        )
        permuted = (self._a[:, None] * hashes[None, :] + self._b[:, None]) % self._prime
        return permuted.min(axis=1)

    def _bands_for(self, signature: np.ndarray) -> list[tuple[int, tuple[int, ...]]]:
        return [
            (band, tuple(signature[band * self.rows : (band + 1) * self.rows].tolist()))
            for band in range(self.bands)
        ]

    def filter(
        self, samples: list[DataSample], stage: str = "minhash_dedup"
    ) -> tuple[list[DataSample], list[RejectedSample]]:
        buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
        kept: list[DataSample] = []
        rejected: list[RejectedSample] = []
        kept_shingles: list[tuple[str, set[str]]] = []
        for sample in samples:
            shingle_set = shingles(tokenize(sample.prompt), self.shingle_k)
            signature = self.signature(shingle_set)
            duplicate_of: str | None = None
            best_j = 0.0
            candidates: set[int] = set()
            for key in self._bands_for(signature):
                candidates.update(buckets.get(key, []))
            for idx in candidates:
                kept_id, kept_set = kept_shingles[idx]
                score = jaccard(shingle_set, kept_set)
                if score > best_j:
                    best_j = score
                    duplicate_of = kept_id
            if duplicate_of is not None and best_j >= self.threshold:
                rejected.append(
                    RejectedSample(
                        sample.id,
                        stage,
                        REASON_NEAR_DUP,
                        f"jaccard={best_j:.3f} >= {self.threshold} vs {duplicate_of}",
                    )
                )
                continue
            kept_index = len(kept_shingles)
            kept_shingles.append((sample.id, shingle_set))
            for key in self._bands_for(signature):
                buckets.setdefault(key, []).append(kept_index)
            kept.append(
                sample.with_provenance(stage, result="kept", jaccard_to_prev=round(best_j, 4))
            )
        return kept, rejected


@dataclass
class CurationResult:
    """Funnel output: survivors, full audit trail, per-stage counts."""

    kept: list[DataSample]
    rejected: list[RejectedSample]
    funnel: list[dict[str, int | str]] = field(default_factory=list)
    contamination_rate: float = 0.0

    def assert_accounted(self, total_input: int) -> None:
        if len(self.kept) + len(self.rejected) != total_input:
            raise AssertionError(
                f"zero-silent-drop violated: kept({len(self.kept)}) + "
                f"rejected({len(self.rejected)}) != input({total_input})"
            )


class CurationPipeline:
    """Hygiene -> exact dedup -> MinHash dedup -> decontamination."""

    def __init__(self, *, minhash: MinHashLSH | None = None, seed: int = 42) -> None:
        self.minhash = minhash or MinHashLSH(seed=seed)

    def run(self, samples: list[DataSample], eval_texts: Sequence[str] = ()) -> CurationResult:
        funnel: list[dict[str, int | str]] = []
        rejected: list[RejectedSample] = []
        current = list(samples)
        funnel.append(
            {"stage": "raw", "input": len(current), "output": len(current), "rejected": 0}
        )

        def _stage(name: str, kept: list[DataSample], stage_rejected: list[RejectedSample]) -> None:
            nonlocal current
            assert len(kept) + len(stage_rejected) == len(current), f"silent drop in {name}"
            funnel.append(
                {
                    "stage": name,
                    "input": len(current),
                    "output": len(kept),
                    "rejected": len(stage_rejected),
                }
            )
            rejected.extend(stage_rejected)
            current = kept

        kept_h, rej_h = hygiene_filter(current)
        _stage("hygiene", kept_h, rej_h)
        kept_e, rej_e = exact_dedup(current)
        _stage("exact_dedup", kept_e, rej_e)
        kept_m, rej_m = self.minhash.filter(current)
        _stage("minhash_dedup", kept_m, rej_m)

        contamination_rate = 0.0
        if eval_texts:
            kept_d, rej_d, contamination_rate = Decontaminator(eval_texts).filter(current)
            _stage("decontamination", kept_d, rej_d)

        result = CurationResult(
            kept=current, rejected=rejected, funnel=funnel, contamination_rate=contamination_rate
        )
        result.assert_accounted(len(samples))
        return result

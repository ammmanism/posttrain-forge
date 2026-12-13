"""Zero-silent-drop invariant, hygiene, exact/MinHash dedup, decontamination."""

from __future__ import annotations

import random

import pytest

from posttrain_forge.curation.decontaminate import Decontaminator
from posttrain_forge.curation.pipeline import (
    CurationPipeline,
    MinHashLSH,
    jaccard,
    shingles,
    tokenize,
)
from posttrain_forge.curation.schema import REASON_CONTAMINATION, DataSample

_POOL = [
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whisky",
    "xray",
    "yankee",
    "zulu",
    "river",
    "mountain",
    "ocean",
    "forest",
    "desert",
    "meadow",
    "harbor",
    "valley",
    "canyon",
    "glacier",
    "prairie",
    "amber",
    "basalt",
    "cobalt",
    "dune",
    "ember",
    "flint",
    "garnet",
    "indigo",
    "jasper",
    "krill",
    "lagoon",
    "magma",
    "mesa",
    "nickel",
    "onyx",
    "pumice",
    "quartz",
    "ridge",
    "sable",
    "talus",
    "umber",
    "vesper",
    "willow",
    "yonder",
    "zephyr",
    "atlas",
]


def _long_prompt(rng: random.Random, i: int) -> str:
    words = rng.sample(_POOL, 55) + [f"unique{i}", "answer", "carefully", "now", "please"]
    return " ".join(words)


def _paraphrase(text: str) -> str:
    words = text.split()
    words[5] = "swift" if words[5] != "swift" else "rapid"
    return " ".join(words)


def _mixed_corpus() -> tuple[list[DataSample], list[str]]:
    rng = random.Random(7)
    base = [
        DataSample(
            id=f"base-{i}",
            task_type="sft",
            prompt=_long_prompt(rng, i),
            response=f"Verified answer {i}.",
        )
        for i in range(40)
    ]
    samples = list(base)
    for j in range(5):  # exact duplicates
        src = base[j]
        samples.append(
            DataSample(id=f"exact-{j}", task_type="sft", prompt=src.prompt, response=src.response)
        )
    for j in range(20):  # near-duplicate paraphrases
        src = base[10 + j]
        samples.append(
            DataSample(
                id=f"near-{j}",
                task_type="sft",
                prompt=_paraphrase(src.prompt),
                response=src.response,
            )
        )
    samples.append(DataSample(id="bad-empty", task_type="sft", prompt="q", response=" "))
    samples.append(
        DataSample(
            id="bad-loop",
            task_type="sft",
            prompt="q",
            response=" ".join(["repeat this phrase again"] * 6),
        )
    )
    samples.append(DataSample(id="bad-json", task_type="sft", prompt="q", response="{invalid"))
    samples.append(
        DataSample(id="bad-trunc", task_type="sft", prompt="q", response="```python\ndef f(:")
    )
    eval_text = (
        " ".join(rng.sample(_POOL, 16))
        + " evalsecret99 must recall exactly this heldout phrase verbatim now please"
    )
    samples.append(
        DataSample(
            id="leak-0",
            task_type="sft",
            prompt=f"please solve this {eval_text}",
            response="Leaked.",
        )
    )
    return samples, [eval_text]


def test_zero_silent_drops_accounting() -> None:
    samples, eval_texts = _mixed_corpus()
    result = CurationPipeline(seed=42).run(samples, eval_texts)
    result.assert_accounted(len(samples))
    assert len(result.kept) + len(result.rejected) == len(samples)


def test_minhash_catches_paraphrases_preserves_distinct() -> None:
    samples, eval_texts = _mixed_corpus()
    result = CurationPipeline(seed=42).run(samples, eval_texts)
    rejected_ids = {r.sample_id for r in result.rejected}
    near_ids = [s.id for s in samples if s.id.startswith("near-")]
    caught = sum(1 for sid in near_ids if sid in rejected_ids)
    assert caught / len(near_ids) >= 0.95
    kept_base = [s for s in result.kept if s.id.startswith("base-")]
    assert len(kept_base) == 40  # all distinct originals preserved


def test_hygiene_reason_codes() -> None:
    samples, eval_texts = _mixed_corpus()
    result = CurationPipeline(seed=42).run(samples, eval_texts)
    by_id = {r.sample_id: r.reason_code for r in result.rejected}
    assert by_id["bad-empty"] == "EMPTY_RESPONSE"
    assert by_id["bad-loop"] == "REPETITIVE_LOOP"
    assert by_id["bad-json"] == "MALFORMED_FORMAT"
    assert by_id["bad-trunc"] == "TRUNCATED_OR_UNFINISHED"
    assert by_id["leak-0"] == REASON_CONTAMINATION


def test_exact_dedup_and_jaccard() -> None:
    minhash = MinHashLSH()
    a = shingles(tokenize("the quick brown fox jumps over"))
    b = shingles(tokenize("the quick brown fox jumps over"))
    assert jaccard(a, b) == 1.0
    sig_a = minhash.signature(a)
    sig_b = minhash.signature(b)
    import numpy as np

    assert np.array_equal(sig_a, sig_b)


def test_decontamination_catches_leaks_and_preserves_clean() -> None:
    rng = random.Random(3)
    eval_text = (
        " ".join(rng.sample(_POOL, 16))
        + " evalsecret7 must recall exactly this heldout phrase verbatim now please"
    )
    clean = DataSample(
        id="clean-0", task_type="sft", prompt=_long_prompt(rng, 999), response="Answer."
    )
    leak_wording = DataSample(
        id="leak-0",
        task_type="sft",
        prompt=f"please solve this {eval_text}",
        response="Leaked answer.",
    )
    # Same 13-gram core with different casing/punctuation still leaks.
    noisy = DataSample(
        id="leak-1",
        task_type="sft",
        prompt="PLEASE SOLVE THIS!!! " + eval_text.upper() + "???",
        response="Leaked again.",
    )
    decontaminator = Decontaminator([eval_text])
    kept, rejected, rate = decontaminator.filter([clean, leak_wording, noisy])
    assert [s.id for s in kept] == ["clean-0"]
    assert {r.sample_id for r in rejected} == {"leak-0", "leak-1"}
    assert all(r.reason_code == REASON_CONTAMINATION for r in rejected)
    assert rate == pytest.approx(2 / 3)


def test_decontamination_substring_path() -> None:
    # Short eval text (>=40 normalized chars, <13 tokens): substring path.
    eval_text = "secret benchmark phrase alpha bravo charlie delta echo"
    sample = DataSample(
        id="sub-0",
        task_type="sft",
        prompt=f"prefix text {eval_text} suffix text here now",
        response="Answer.",
    )
    kept, rejected, _rate = Decontaminator([eval_text]).filter([sample])
    assert kept == []
    assert rejected[0].reason_code == REASON_CONTAMINATION

"""Assistant masking and dense packing invariants (pure CPU, no torch needed)."""

from __future__ import annotations

from collections import Counter

from posttrain_forge.data.packing import pack_labeled, pack_token_ids
from posttrain_forge.data.templates import (
    IGNORE_INDEX,
    ByteTokenizer,
    Message,
    build_example,
)


def _example() -> tuple[list[int], list[int], list[int]]:
    tokenizer = ByteTokenizer()
    example = build_example(
        [
            Message("system", "Be terse."),
            Message("user", "Hi?"),
            Message("assistant", "Hello!"),
        ],
        tokenizer,
    )
    assistant_ids = tokenizer.encode("Hello!") + tokenizer.encode("<|end|>")
    return example.input_ids, example.labels, assistant_ids


def test_masking_supervised_tokens_are_exactly_assistant() -> None:
    input_ids, labels, assistant_ids = _example()
    assert len(input_ids) == len(labels)
    supervised = [tok for tok in labels if tok != IGNORE_INDEX]
    assert supervised == assistant_ids
    # Semantic check: label equals input id exactly at supervised positions,
    # and every prompt (pre-assistant) position is masked.
    for tok, label in zip(input_ids, labels, strict=True):
        assert label in (tok, IGNORE_INDEX)
    first_supervised = labels.index(assistant_ids[0])
    assert all(label == IGNORE_INDEX for label in labels[:first_supervised])


def test_packing_preserves_exact_token_counts() -> None:
    examples = [[1, 2, 3], [4], [5, 6], [7, 8, 9, 10]]
    packed = pack_token_ids(examples, 4, pad_id=999, shuffle=False)
    flat = [tok for row in packed for tok in row]
    non_pad = [tok for tok in flat if tok != 999]
    assert Counter(non_pad) == Counter(tok for ex in examples for tok in ex)
    assert len(non_pad) == 10  # 3+1+2+4 tokens: no truncation, no duplication
    assert all(len(row) == 4 for row in packed)


def test_packing_is_deterministic_with_seed() -> None:
    examples = [[i] for i in range(20)]
    first = pack_token_ids(examples, 8, pad_id=-1, seed=7, shuffle=True)
    second = pack_token_ids(examples, 8, pad_id=-1, seed=7, shuffle=True)
    assert first == second


def test_pack_labeled_keeps_ids_and_labels_aligned() -> None:
    input_ids, labels, assistant_ids = _example()
    packed = pack_labeled([input_ids], [labels], 16, pad_id=999, shuffle=False)
    flat_ids = [tok for row in packed.input_ids for tok in row if tok != 999]
    flat_labels = [tok for row in packed.labels for tok in row if tok != IGNORE_INDEX]
    assert flat_ids == input_ids
    assert flat_labels == assistant_ids
    assert all(len(row) == 16 for row in packed.input_ids + packed.labels)

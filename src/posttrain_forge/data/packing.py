"""Dense sequence packing: concatenate examples, chunk, minimal padding.

With ``drop_last=False`` every input token appears exactly once across the
packed blocks (only the final block is padded); with ``drop_last=True`` any
incomplete tail block is discarded. Shuffling is deterministic via ``seed``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class PackedBatch:
    """Packed blocks of (input_ids, labels) of length ``seq_len`` each."""

    input_ids: list[list[int]]
    labels: list[list[int]]


def _shuffled(examples: list[list[int]], seed: int, shuffle: bool) -> list[list[int]]:
    items = [list(item) for item in examples]
    if shuffle:
        random.Random(seed).shuffle(items)
    return items


def pack_token_ids(
    examples: list[list[int]],
    seq_len: int,
    *,
    pad_id: int,
    seed: int = 0,
    shuffle: bool = True,
    drop_last: bool = False,
) -> list[list[int]]:
    """Pack tokenized examples into fixed-length blocks."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    flat: list[int] = [tok for item in _shuffled(examples, seed, shuffle) for tok in item]
    blocks = [flat[start : start + seq_len] for start in range(0, len(flat), seq_len)]
    if blocks and len(blocks[-1]) < seq_len:
        if drop_last:
            blocks.pop()
        else:
            blocks[-1] = [*blocks[-1], *([pad_id] * (seq_len - len(blocks[-1])))]
    return [block for block in blocks if block]


def pack_labeled(
    input_ids: list[list[int]],
    labels: list[list[int]],
    seq_len: int,
    *,
    pad_id: int,
    ignore_index: int = -100,
    seed: int = 0,
    shuffle: bool = True,
    drop_last: bool = False,
) -> PackedBatch:
    """Pack (input_ids, labels) pairs keeping ids and labels aligned."""
    if len(input_ids) != len(labels):
        raise ValueError("input_ids and labels must have the same number of examples")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    order = list(range(len(input_ids)))
    if shuffle:
        random.Random(seed).shuffle(order)
    flat_ids: list[int] = []
    flat_labels: list[int] = []
    for idx in order:
        if len(input_ids[idx]) != len(labels[idx]):
            raise ValueError("each example's input_ids and labels must align")
        flat_ids.extend(input_ids[idx])
        flat_labels.extend(labels[idx])
    ids_blocks: list[list[int]] = []
    label_blocks: list[list[int]] = []
    for start in range(0, len(flat_ids), seq_len):
        ids_chunk = flat_ids[start : start + seq_len]
        labels_chunk = flat_labels[start : start + seq_len]
        if len(ids_chunk) < seq_len:
            if drop_last:
                break
            pad_len = seq_len - len(ids_chunk)
            ids_chunk = [*ids_chunk, *([pad_id] * pad_len)]
            labels_chunk = [*labels_chunk, *([ignore_index] * pad_len)]
        ids_blocks.append(ids_chunk)
        label_blocks.append(labels_chunk)
    return PackedBatch(input_ids=ids_blocks, labels=label_blocks)

"""Chat formatting with assistant-only loss masking.

Every non-assistant token (system/user turns, role markers, separators) is
labeled ``-100`` so cross-entropy optimizes exclusively over assistant
completions (plus the assistant end marker, so the model learns to stop).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

IGNORE_INDEX = -100
SPECIAL_TOKENS: dict[str, int] = {
    "<|system|>": 256,
    "<|user|>": 257,
    "<|assistant|>": 258,
    "<|end|>": 259,
}
PAD_TOKEN_ID = 260
VOCAB_SIZE = 261
_SPECIAL_RE = re.compile("|".join(re.escape(tok) for tok in SPECIAL_TOKENS))


class Tokenizer(Protocol):
    """Minimal encode contract used by the template builders."""

    def encode(self, text: str) -> list[int]:
        """Encode *text* into token ids."""
        ...


class ByteTokenizer:
    """UTF-8 byte tokenizer: ids 0-255 are bytes, 256+ are special tokens."""

    pad_token_id: int = PAD_TOKEN_ID
    vocab_size: int = VOCAB_SIZE

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        pos = 0
        for match in _SPECIAL_RE.finditer(text):
            ids.extend(text[pos : match.start()].encode("utf-8"))
            ids.append(SPECIAL_TOKENS[match.group(0)])
            pos = match.end()
        ids.extend(text[pos:].encode("utf-8"))
        return ids


@dataclass(frozen=True)
class Message:
    """One chat turn."""

    role: str
    content: str


def format_messages(messages: list[Message]) -> str:
    """Render messages with role markers; assistant turns end with <|end|>."""
    parts: list[str] = []
    for message in messages:
        parts.append(f"<|{message.role}|>\n{message.content}\n")
        if message.role == "assistant":
            parts.append("<|end|>\n")
    return "".join(parts)


@dataclass(frozen=True)
class EncodedExample:
    """Token ids plus assistant-masked labels aligned position-wise."""

    input_ids: list[int]
    labels: list[int]


def build_example(messages: list[Message], tokenizer: Tokenizer) -> EncodedExample:
    """Encode a chat transcript, masking every non-assistant token to -100."""
    input_ids: list[int] = []
    labels: list[int] = []
    for message in messages:
        is_assistant = message.role == "assistant"
        segments = [(f"<|{message.role}|>\n", False), (message.content, is_assistant)]
        if is_assistant:
            segments.append(("<|end|>", True))
        segments.append(("\n", False))
        for text, train_on in segments:
            ids = tokenizer.encode(text)
            input_ids.extend(ids)
            labels.extend(ids if train_on else [IGNORE_INDEX] * len(ids))
    return EncodedExample(input_ids=input_ids, labels=labels)

"""Assistant-masked SFT for TinyCausalLM (CI) or HF models (GPU, --model-name)."""

from __future__ import annotations

import argparse

import torch
from torch import nn

from posttrain_forge.data.packing import pack_labeled
from posttrain_forge.data.templates import (
    ByteTokenizer,
    Message,
    Tokenizer,
    build_example,
)
from posttrain_forge.training.pretrain import (
    Batch,
    TrainConfig,
    TrainResult,
    train_causal_lm,
)


def build_sft_batches(
    conversations: list[list[Message]],
    tokenizer: Tokenizer,
    *,
    seq_len: int = 64,
    batch_size: int = 4,
    pad_id: int = 260,
    seed: int = 0,
) -> list[Batch]:
    """Encode conversations (assistant-masked), pack densely, tensor-batch."""
    examples = [build_example(msgs, tokenizer) for msgs in conversations]
    packed = pack_labeled(
        [ex.input_ids for ex in examples],
        [ex.labels for ex in examples],
        seq_len,
        pad_id=pad_id,
        seed=seed,
        shuffle=False,
    )
    batches: list[Batch] = []
    for start in range(0, len(packed.input_ids), batch_size):
        ids = torch.tensor(packed.input_ids[start : start + batch_size], dtype=torch.long)
        labels = torch.tensor(packed.labels[start : start + batch_size], dtype=torch.long)
        batches.append((ids, labels))
    return batches


def train_sft(
    model: nn.Module, batches: list[Batch], config: TrainConfig | None = None
) -> TrainResult:
    """Fine-tune *model* with assistant-masked loss (batches carry -100 labels)."""
    return train_causal_lm(model, batches, config)


def build_hf_model(model_name: str, device: str = "cpu") -> nn.Module:
    """Load an HF causal LM lazily (requires the [cuda] extra on GPU runs)."""
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "transformers is required for --model-name; install with: pip install -e '.[cuda]'"
        ) from exc
    model: nn.Module = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=False)
    return model.to(device)


def tiny_conversations() -> list[list[Message]]:
    """Small deterministic chat set for the CPU smoke run."""
    pairs = [
        ("What is 2+2?", "2+2 equals 4."),
        ("Name a primary color.", "Red is a primary color."),
        ("Say hello.", "Hello! How can I help?"),
        ("What is the capital of France?", "The capital of France is Paris."),
    ]
    return [
        [Message("system", "Answer briefly."), Message("user", q), Message("assistant", a)]
        for q, a in pairs
    ]


def main(argv: list[str] | None = None) -> int:
    """CPU smoke SFT (--tiny) or HF SFT (--model-name Qwen/Qwen2.5-1.5B on GPU)."""
    parser = argparse.ArgumentParser(description="Assistant-masked SFT.")
    parser.add_argument("--model-name", default=None, help="HF model id, e.g. Qwen/Qwen2.5-1.5B")
    parser.add_argument("--tiny", action="store_true", help="Use TinyCausalLM on CPU")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.model_name and not args.tiny:
        model = build_hf_model(args.model_name, device=args.device)
    else:
        from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig

        torch.manual_seed(args.seed)
        model = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=256))
    batches = build_sft_batches(tiny_conversations(), ByteTokenizer(), seed=args.seed)
    result = train_sft(model, batches, TrainConfig(epochs=args.epochs, seed=args.seed))
    print(f"sft: final_loss={result.final_loss:.4f} steps={result.optimizer_steps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

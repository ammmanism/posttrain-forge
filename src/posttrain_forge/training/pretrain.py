"""Micro-pretraining loop: AdamW, warmup+cosine LR, grad-accum, clipping."""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

Batch = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class TrainConfig:
    """Training-loop hyperparameters."""

    lr: float = 3e-3
    epochs: int = 3
    warmup_steps: int = 5
    min_lr_ratio: float = 0.1
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    seed: int = 0


@dataclass
class TrainResult:
    """Outcome of a training run."""

    final_loss: float
    losses: list[float]
    optimizer_steps: int
    tokens_seen: int
    elapsed_sec: float


def lr_at_step(step: int, total_steps: int, config: TrainConfig) -> float:
    """Linear warmup then cosine decay to ``min_lr_ratio * lr``."""
    if step < config.warmup_steps:
        return config.lr * float(step + 1) / max(1, config.warmup_steps)
    progress = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    floor = config.min_lr_ratio
    return config.lr * (floor + (1.0 - floor) * cosine)


def _model_loss(model: nn.Module, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    output = model(input_ids, labels=labels)  # TinyCausalLM or HF-compatible
    loss = getattr(output, "loss", None)
    if loss is None and isinstance(output, dict):
        loss = output.get("loss")
    if loss is None:
        raise TypeError("model forward must return an object with a .loss")
    return loss


def evaluate_loss(model: nn.Module, batches: Iterable[Batch]) -> float:
    """Mean next-token loss over *batches* under no_grad."""
    was_training = model.training
    model.eval()
    losses: list[torch.Tensor] = []
    with torch.no_grad():
        for input_ids, labels in batches:
            losses.append(_model_loss(model, input_ids, labels))
    if was_training:
        model.train()
    if not losses:
        raise ValueError("no batches to evaluate")
    return float(torch.stack(losses).mean().item())


def train_causal_lm(
    model: nn.Module,
    batches: Sequence[Batch],
    config: TrainConfig | None = None,
) -> TrainResult:
    """Train *model* on (input_ids, labels) batches. Labels may use -100."""
    cfg = config or TrainConfig()
    torch.manual_seed(cfg.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")
    if not batches:
        raise ValueError("no training batches")
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    micro_steps = cfg.epochs * len(batches)
    total_steps = max(1, micro_steps // max(1, cfg.grad_accum_steps))
    losses: list[float] = []
    tokens_seen = 0
    opt_step = 0
    start = time.perf_counter()
    model.train()
    for _ in range(cfg.epochs):
        for input_ids, labels in batches:
            for group in optimizer.param_groups:
                group["lr"] = lr_at_step(opt_step, total_steps, cfg)
            loss = _model_loss(model, input_ids, labels) / cfg.grad_accum_steps
            loss.backward()
            tokens_seen += int(input_ids.numel())
            if (len(losses) + 1) % cfg.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
            losses.append(float(loss.item()) * cfg.grad_accum_steps)
    return TrainResult(
        final_loss=losses[-1] if losses else float("nan"),
        losses=losses,
        optimizer_steps=opt_step,
        tokens_seen=tokens_seen,
        elapsed_sec=time.perf_counter() - start,
    )


def make_batches(
    packed: Sequence[Sequence[int]], batch_size: int, *, labels_from_input: bool = True
) -> list[Batch]:
    """Chunk packed blocks into (input_ids, labels) tensor batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    batches: list[Batch] = []
    for start in range(0, len(packed), batch_size):
        chunk = [list(row) for row in packed[start : start + batch_size]]
        ids = torch.tensor(chunk, dtype=torch.long)
        batches.append((ids, ids.clone() if labels_from_input else ids))
    return batches


def main(argv: list[str] | None = None) -> int:
    """CPU smoke pretraining on seeded random tokens."""
    parser = argparse.ArgumentParser(description="Micro-pretrain TinyCausalLM (CPU smoke).")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig

    torch.manual_seed(args.seed)
    cfg = TinyLMConfig(vocab_size=261, max_seq_len=128)
    model = TinyCausalLM(cfg)
    blocks = torch.randint(0, cfg.vocab_size, (args.seq_len * 8, args.seq_len)).tolist()
    batches = make_batches(blocks, batch_size=8)
    result = train_causal_lm(model, batches, TrainConfig(epochs=1, lr=3e-3, seed=args.seed))
    print(f"pretrain: steps={result.optimizer_steps} final_loss={result.final_loss:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""On-Policy Distillation (OPD) with T4-friendly reverse-KL estimators.

The student generates its own rollouts y ~ pi_theta(.|x) (no exposure bias);
the teacher only *scores* those tokens. Two estimators, both avoiding a
materialized [B, T, V] float32 copy beyond the model's own logits:

- sampled-token (REINFORCE) reverse KL: loss = mean(logp_s * (logp_s - logp_T)_detached)
- top-k (k=64) reverse KL over the union of student/teacher top-k, chunked
  over flattened positions so peak extra memory is O(chunk_k * V) slices.

Entropy-collapse guard: per-step student entropy + KL gap are logged, and a
warning flag is raised when entropy falls below a configurable floor.
Self-distillation mode reuses the same weights: the teacher sees an extra
rich context (CoT/reference) prepended, the student does not — zero extra
model VRAM (and on PEFT models, reference scoring uses disable_adapter()).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import torch
from torch import nn


def reverse_kl_estimate(student_logp: torch.Tensor, teacher_logp: torch.Tensor) -> torch.Tensor:
    """Sampled-token estimate of KL(student || teacher): mean(logp_s - logp_T)."""
    return (student_logp - teacher_logp).mean()


def opd_reinforce_loss(student_logp: torch.Tensor, teacher_logp: torch.Tensor) -> torch.Tensor:
    """REINFORCE form: gradient = E[(logp_s - logp_T) * grad logp_s] (detached weight)."""
    weight = (student_logp - teacher_logp).detach()
    return (student_logp * weight).mean()


def token_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Mean per-token entropy of a distribution given by logits (..., V)."""
    logps = torch.log_softmax(logits.float(), dim=-1)
    return -(logps.exp() * logps).sum(dim=-1).mean()


def full_reverse_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """Exact KL(pi_s || pi_T) over the full vocabulary (reference for tests)."""
    logp_s = torch.log_softmax(student_logits.float(), dim=-1)
    logp_t = torch.log_softmax(teacher_logits.float(), dim=-1)
    return (logp_s.exp() * (logp_s - logp_t)).sum(dim=-1).mean()


def _topk_kl_chunk(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, k: int
) -> torch.Tensor:
    """Exact KL over the renormalized union of top-k supports, one chunk."""
    device = student_logits.device
    vocab = student_logits.shape[-1]
    k_eff = min(k, vocab)
    top_s = torch.topk(student_logits, k_eff, dim=-1).indices
    top_t = torch.topk(teacher_logits, k_eff, dim=-1).indices
    union = torch.zeros_like(student_logits, dtype=torch.bool)
    union.scatter_(-1, top_s, True)
    union.scatter_(-1, top_t, True)
    neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)
    masked_s = torch.where(union, student_logits.float(), neg_inf)
    masked_t = torch.where(union, teacher_logits.float(), neg_inf)
    logp_s = torch.log_softmax(masked_s, dim=-1)
    logp_t = torch.log_softmax(masked_t, dim=-1)
    diff = torch.where(union, logp_s - logp_t, torch.zeros_like(logp_s))
    kl = (logp_s.exp() * diff).sum(dim=-1)
    return kl.mean()


def topk_reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    k: int = 64,
    chunk_positions: int = 1024,
) -> torch.Tensor:
    """Top-k union reverse KL, chunked over flattened (B*T) positions.

    Avoids materializing extra [B, T, V] float tensors: each chunk touches
    only ``chunk_positions * V`` logits at a time.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have identical shapes")
    flat_s = student_logits.reshape(-1, student_logits.shape[-1])
    flat_t = teacher_logits.reshape(-1, teacher_logits.shape[-1])
    total = flat_s.shape[0]
    if total == 0:
        return torch.zeros((), device=student_logits.device, dtype=torch.float32)
    losses: list[torch.Tensor] = []
    for start in range(0, total, max(1, chunk_positions)):
        end = min(total, start + max(1, chunk_positions))
        losses.append(_topk_kl_chunk(flat_s[start:end], flat_t[start:end], k))
    weight = torch.tensor(
        [min(total, s + chunk_positions) - s for s in range(0, total, max(1, chunk_positions))],
        dtype=torch.float32,
        device=student_logits.device,
    )
    return (torch.stack(losses) * weight).sum() / weight.sum()


@dataclass(frozen=True)
class OPDConfig:
    """Hyperparameters for on-policy distillation training."""

    estimator: str = "reinforce"  # "reinforce" | "topk"
    top_k: int = 64
    chunk_positions: int = 1024
    lr: float = 5e-3
    steps: int = 10
    temperature: float = 1.0
    max_new_tokens: int = 16
    entropy_floor: float = 0.5
    candidate_ids: tuple[int, ...] | None = None
    seed: int = 0


@dataclass
class OPDHistory:
    """Per-step KL/entropy telemetry with entropy-collapse warnings."""

    kl_estimates: list[float] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)
    entropy_warnings: int = 0


def _sampled_tokens(
    model: nn.Module,
    prompts: torch.Tensor,
    config: OPDConfig,
    generator: torch.Generator,
) -> torch.Tensor:
    """Generate student completions; returns full sequences (prompt + new)."""
    current = prompts
    with torch.no_grad():
        for _ in range(config.max_new_tokens):
            output = model(current)
            logits = output.logits if hasattr(output, "logits") else output[0]
            next_logits = logits[:, -1, :].float()
            if config.candidate_ids is not None:
                allowed = torch.full_like(next_logits, float("-inf"))
                idx = list(config.candidate_ids)
                allowed[:, idx] = next_logits[:, idx]
                next_logits = allowed
            if config.temperature <= 0:
                token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(next_logits / config.temperature, dim=-1)
                token = torch.multinomial(probs, 1, generator=generator)
            current = torch.cat([current, token], dim=1)
    return current


def _completion_logps(
    model: nn.Module, sequences: torch.Tensor, prompt_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(sampled-token logps, logits) over completion positions."""
    output = model(sequences)
    logits = output.logits if hasattr(output, "logits") else output[0]
    logps = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    if prompt_len < sequences.shape[1]:
        token_logps = logps.gather(-1, sequences[:, 1:].unsqueeze(-1)).squeeze(-1)
        completion = token_logps[:, prompt_len - 1 :]
        completion_logits = logits[:, prompt_len - 1 :]
    else:  # pragma: no cover - no completion tokens
        completion = logps.new_zeros(sequences.shape[0], 0)
        completion_logits = logits[:, :0]
    return completion, completion_logits


def _teacher_logps_and_logits(
    teacher: nn.Module | None,
    student_model: nn.Module,
    sequences: torch.Tensor,
    prompt_len: int,
    teacher_context_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher log-probs on student tokens (self-distill if teacher is None)."""
    if teacher is None:
        if teacher_context_ids is None:
            raise ValueError("self-distillation requires teacher_context_ids")
        context = teacher_context_ids.to(sequences.device)
        if context.ndim == 1:
            context = context.unsqueeze(0).repeat(sequences.shape[0], 1)
        teacher_sequences = torch.cat([context, sequences], dim=1)
        teacher_prompt_len = prompt_len + context.shape[1]
        logps, logits = _completion_logps(student_model, teacher_sequences, teacher_prompt_len)
        return logps, logits
    # PEFT teachers/readers: reference scoring reuses base weights when possible.
    disable = getattr(teacher, "disable_adapter", None)
    if callable(disable):
        with disable():
            return _completion_logps(teacher, sequences, prompt_len)
    return _completion_logps(teacher, sequences, prompt_len)


def train_opd(
    student: nn.Module,
    teacher: nn.Module | None,
    prompts: torch.Tensor,
    config: OPDConfig | None = None,
    *,
    teacher_context_ids: torch.Tensor | None = None,
) -> OPDHistory:
    """On-policy distillation loop with entropy-collapse guard telemetry."""
    cfg = config or OPDConfig()
    if cfg.estimator not in ("reinforce", "topk"):
        raise ValueError(f"unknown OPD estimator: {cfg.estimator}")
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    del rng
    generator = torch.Generator().manual_seed(cfg.seed)
    params = [p for p in student.parameters() if p.requires_grad]
    if not params:
        raise ValueError("student has no trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    history = OPDHistory()
    prompt_len = prompts.shape[1]
    for _step in range(cfg.steps):
        # 1) Student generates its own rollouts (on-policy).
        sequences = _sampled_tokens(student, prompts, cfg, generator)
        # 2) Teacher scores the student's sampled tokens (teacher may be self).
        with torch.no_grad():
            teacher_logps, _ = _teacher_logps_and_logits(
                teacher, student, sequences, prompt_len, teacher_context_ids
            )
        # 3) Student log-probs on its own samples + entropy guard.
        student_logps, student_logits = _completion_logps(student, sequences, prompt_len)
        entropy = (
            float(token_entropy(student_logits).item()) if student_logits.numel() else float("nan")
        )
        if math.isfinite(entropy) and entropy < cfg.entropy_floor:
            history.entropy_warnings += 1
        kl_value = float(reverse_kl_estimate(student_logps.detach(), teacher_logps).item())
        if cfg.estimator == "reinforce":
            loss = opd_reinforce_loss(student_logps, teacher_logps)
        else:
            with torch.no_grad():
                teacher_full = teacher if teacher is not None else student
                if teacher is None and teacher_context_ids is not None:
                    # Self-distillation top-k uses student-with-context logits.
                    context = teacher_context_ids.to(sequences.device)
                    if context.ndim == 1:
                        context = context.unsqueeze(0).repeat(sequences.shape[0], 1)
                    teacher_seqs = torch.cat([context, sequences], dim=1)
                    out_t = teacher_full(teacher_seqs)
                    logits_t_full = out_t.logits if hasattr(out_t, "logits") else out_t[0]
                    teacher_logits = logits_t_full[:, prompt_len - 1 + context.shape[1] :]
                else:
                    out_t = teacher_full(sequences)
                    logits_t_full = out_t.logits if hasattr(out_t, "logits") else out_t[0]
                    teacher_logits = logits_t_full[:, prompt_len - 1 :]
            loss = topk_reverse_kl(
                student_logits, teacher_logits, k=cfg.top_k, chunk_positions=cfg.chunk_positions
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        history.kl_estimates.append(kl_value)
        history.losses.append(float(loss.item()))
        history.entropies.append(entropy)
    return history


def distill_fixed_batch(
    student: nn.Module,
    teacher: nn.Module,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    steps: int = 30,
    lr: float = 5e-3,
    estimator: str = "topk",
    top_k: int = 64,
) -> list[float]:
    """Distill on a fixed batch; returns per-step reverse-KL estimates.

    Used for controlled monotonicity checks: KL(student||teacher) measured on
    the same fixed completion tokens before each update.
    """
    if estimator not in ("reinforce", "topk"):
        raise ValueError(f"unknown OPD estimator: {estimator}")
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    prompt_len = int((completion_mask == 0).all(dim=0).nonzero().numel())  # unused guard
    del prompt_len
    # Completion positions are given by the mask (aligned with input_ids).
    first_completion = (
        int((completion_mask[0] > 0).nonzero().flatten()[0].item())
        if (completion_mask[0] > 0).any()
        else input_ids.shape[1]
    )
    history: list[float] = []
    was_training = student.training
    student.train()
    for _ in range(steps):
        student_logps, student_logits = _completion_logps(student, input_ids, first_completion)
        with torch.no_grad():
            teacher_logps, teacher_logits = _completion_logps(teacher, input_ids, first_completion)
        # Report the true (non-negative) top-k KL on this fixed batch,
        # regardless of which estimator drives the gradient.
        kl_value = float(topk_reverse_kl(student_logits.detach(), teacher_logits, k=top_k).item())
        history.append(kl_value)
        if estimator == "reinforce":
            loss = opd_reinforce_loss(student_logps, teacher_logps)
        else:
            loss = topk_reverse_kl(student_logits, teacher_logits, k=top_k)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
    if not was_training:
        student.eval()
    return history


__all__ = [
    "OPDConfig",
    "OPDHistory",
    "distill_fixed_batch",
    "full_reverse_kl",
    "opd_reinforce_loss",
    "reverse_kl_estimate",
    "token_entropy",
    "topk_reverse_kl",
    "train_opd",
]

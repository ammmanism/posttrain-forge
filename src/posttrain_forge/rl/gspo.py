"""Group Sequence Policy Optimization (GSPO) + T4 precision policy.

Sequence-level importance ratio s_i(theta) = exp(mean_t log ratio_t) with
sequence-level clipping and optional k3 KL. Length normalization makes the
ratio concentrate (variance ~ 1/|y|), which is the stability win over
token-level GRPO ratios under rollout/trainer precision noise.

Hardware constraint (16GB T4, SM 7.5): fp16 + GradScaler + SDPA attention on
SM < 8.0; never bf16/flash-attention there. Reference log-probs on PEFT models
must reuse the base weights via ``disable_adapter()`` (zero duplicate VRAM).
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

import torch
from torch import nn

from posttrain_forge.rl.grpo import k3_kl


def resolve_precision(
    device: str = "cpu", capability: tuple[int, int] | None = None
) -> dict[str, object]:
    """Precision/attention policy: fp16+scaler+sdpa below SM 8.0, bf16 above."""
    if device != "cuda":
        return {"dtype": "float32", "attn_implementation": "sdpa", "use_grad_scaler": False}
    major = capability[0] if capability is not None else torch.cuda.get_device_capability()[0]
    if major < 8:
        return {"dtype": "float16", "attn_implementation": "sdpa", "use_grad_scaler": True}
    return {"dtype": "bfloat16", "attn_implementation": "sdpa", "use_grad_scaler": False}


def autocast_and_scaler(
    device: str, capability: tuple[int, int] | None = None
) -> tuple[AbstractContextManager[None], torch.amp.GradScaler | None]:
    """Return (autocast context, GradScaler|None) honoring resolve_precision."""
    cfg = resolve_precision(device, capability)
    if device != "cuda":
        return nullcontext(), None
    dtype = torch.float16 if cfg["dtype"] == "float16" else torch.bfloat16
    ctx = torch.autocast(device_type="cuda", dtype=dtype)
    scaler = torch.amp.GradScaler("cuda") if cfg["use_grad_scaler"] else None
    return ctx, scaler


def sequence_importance_ratio(
    logp_policy: torch.Tensor,
    logp_old: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """s_i(theta) = exp(mean over masked tokens of (logp_theta - logp_old)).

    Shapes: logps/mask (B, T) -> ratios (B,). Length-normalized, so the
    ratio stays finite and concentrated even for very long sequences.
    """
    weights = mask.float()
    lengths = weights.sum(dim=1).clamp_min(1.0)
    mean_log_ratio = ((logp_policy - logp_old) * weights).sum(dim=1) / lengths
    return torch.exp(mean_log_ratio.clamp(-20.0, 20.0))


def gspo_loss(
    logp_policy: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    logp_ref: torch.Tensor | None = None,
    beta_kl: float = 0.0,
) -> torch.Tensor:
    """Sequence-level clipped surrogate (+ optional token-mean k3 KL)."""
    ratios = sequence_importance_ratio(logp_policy, logp_old, mask)
    clipped = torch.clamp(ratios, 1.0 - eps_low, 1.0 + eps_high)
    per_sequence = -torch.minimum(ratios * advantages, clipped * advantages)
    active = (mask.float().sum(dim=1) > 0).float()
    loss = (per_sequence * active).sum() / active.sum().clamp_min(1.0)
    if beta_kl > 0 and logp_ref is not None:
        weights = mask.float()
        kl_tokens = k3_kl(logp_ref, logp_policy)
        kl_mean = (kl_tokens * weights).sum() / weights.sum().clamp_min(1.0)
        loss = loss + beta_kl * kl_mean
    return loss


def simulate_precision_noise(
    *,
    n_sequences: int = 64,
    seq_len: int = 128,
    token_logratio_std: float = 0.35,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Compare token-level (GRPO) vs sequence-level (GSPO) ratio stability.

    Per-token log-ratio perturbations simulate FP16-vs-FP32 rollout/trainer
    noise. Token ratios exp(delta_t) keep full variance; sequence ratios
    exp(mean_t delta_t) concentrate by ~1/sqrt(T) — the GSPO stability win.
    """
    generator = torch.Generator().manual_seed(seed)
    deltas = torch.randn(n_sequences, seq_len, generator=generator) * token_logratio_std
    token_ratios = torch.exp(deltas)
    mask = torch.ones_like(deltas)
    gspo_ratios = sequence_importance_ratio(deltas, torch.zeros_like(deltas), mask)

    def _stats(name: str, ratios: torch.Tensor) -> dict[str, float]:
        clipped = ((ratios < 0.8) | (ratios > 1.28)).float().mean()
        std = float(ratios.std(unbiased=False).item())
        return {
            "algorithm": name,  # type: ignore[dict-item]
            "importance_ratio_std": std,
            "clipped_fraction": float(clipped.item()),
            "precision_noise_stability": 1.0 / (1.0 + std),
        }

    return {
        "grpo": _stats("grpo", token_ratios),
        "gspo": _stats("gspo", gspo_ratios),
    }


def reference_logprobs(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Log-probs under the reference policy, reusing base weights when PEFT.

    If *model* exposes ``disable_adapter`` (PEFT), reference log-probs are
    computed with adapters disabled — zero duplicate weights in VRAM.
    Otherwise the model itself is used as its own snapshot reference.
    """
    disable = getattr(model, "disable_adapter", None)
    was_training = model.training
    model.eval()
    try:
        if callable(disable):
            with disable():
                output = model(input_ids)
        else:
            with torch.no_grad():
                output = model(input_ids)
    finally:
        if was_training:
            model.train()
    logits = output.logits if hasattr(output, "logits") else output[0]
    return torch.log_softmax(logits[:, :-1].float(), dim=-1)

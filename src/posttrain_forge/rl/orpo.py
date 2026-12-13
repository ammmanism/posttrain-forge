"""Odds Ratio Preference Optimization (ORPO): single-stage, reference-free.

ORPO merges SFT and preference learning into one stage:

    L_ORPO = L_SFT(chosen) + lambda * (-log sigmoid(log odds_w - log odds_l))

where odds are computed from length-normalized average log-probabilities.
No frozen reference model and no separate SFT stage are required.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from posttrain_forge.rl.preference import completion_logprobs


@dataclass
class ORPOResult:
    """ORPO loss decomposition (batch means)."""

    loss: torch.Tensor
    sft_loss: torch.Tensor
    odds_loss: torch.Tensor
    chosen_log_odds: torch.Tensor
    rejected_log_odds: torch.Tensor
    accuracy: torch.Tensor


def _log_odds(avg_logp: torch.Tensor) -> torch.Tensor:
    """log(P/(1-P)) with P = exp(avg_logp), clamped away from 0/1."""
    p = torch.exp(avg_logp.clamp(max=-1e-6)).clamp(min=1e-8, max=1.0 - 1e-6)
    return torch.log(p) - torch.log1p(-p)


def orpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    chosen_lengths: torch.Tensor,
    rejected_lengths: torch.Tensor,
    *,
    odds_lambda: float = 0.1,
) -> ORPOResult:
    """ORPO loss from summed completion log-probs (no reference terms)."""
    chosen_lengths = chosen_lengths.float().clamp_min(1.0)
    rejected_lengths = rejected_lengths.float().clamp_min(1.0)
    avg_chosen = policy_chosen / chosen_lengths
    avg_rejected = policy_rejected / rejected_lengths
    sft_loss = -avg_chosen.mean()
    chosen_log_odds = _log_odds(avg_chosen)
    rejected_log_odds = _log_odds(avg_rejected)
    odds_loss = -torch.nn.functional.logsigmoid(chosen_log_odds - rejected_log_odds).mean()
    loss = sft_loss + odds_lambda * odds_loss
    accuracy = (chosen_log_odds > rejected_log_odds).float().mean()
    return ORPOResult(
        loss=loss,
        sft_loss=sft_loss,
        odds_loss=odds_loss,
        chosen_log_odds=chosen_log_odds.mean(),
        rejected_log_odds=rejected_log_odds.mean(),
        accuracy=accuracy,
    )


@dataclass(frozen=True)
class ORPOConfig:
    """Hyperparameters for optimize_orpo."""

    odds_lambda: float = 0.1
    lr: float = 5e-3
    epochs: int = 30
    seed: int = 0


@dataclass
class ORPOHistory:
    """Per-epoch ORPO telemetry."""

    losses: list[float]
    sft_losses: list[float]
    odds_losses: list[float]
    margins: list[float]


def optimize_orpo(
    model: nn.Module,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    config: ORPOConfig | None = None,
) -> ORPOHistory:
    """Single-stage ORPO training. Deliberately takes NO reference model."""
    cfg = config or ORPOConfig()
    torch.manual_seed(cfg.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    history = ORPOHistory(losses=[], sft_losses=[], odds_losses=[], margins=[])
    for _ in range(cfg.epochs):
        optimizer.zero_grad(set_to_none=True)
        pol_c, len_c = completion_logprobs(model, chosen_ids, completion_mask)
        pol_r, len_r = completion_logprobs(model, rejected_ids, completion_mask)
        result = orpo_loss(pol_c, pol_r, len_c.float(), len_r.float(), odds_lambda=cfg.odds_lambda)
        result.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        history.losses.append(float(result.loss.item()))
        history.sft_losses.append(float(result.sft_loss.item()))
        history.odds_losses.append(float(result.odds_loss.item()))
        history.margins.append(float((result.chosen_log_odds - result.rejected_log_odds).item()))
    return history

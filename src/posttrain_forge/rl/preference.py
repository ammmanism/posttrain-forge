"""Preference optimization: exact DPO and SimPO in pure PyTorch.

DPO (Rafailov et al.) maximizes the Bradley-Terry preference likelihood of
implicit rewards ``beta * (log pi_theta - log pi_ref)``. SimPO (Meng et al.)
is reference-free: it uses length-normalized average log-probability as the
reward and a target margin ``gamma``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class PreferenceLossResult:
    """Loss plus implicit-reward telemetry (all tensors are batch means)."""

    loss: torch.Tensor
    chosen_reward: torch.Tensor
    rejected_reward: torch.Tensor
    reward_margin: torch.Tensor
    accuracy: torch.Tensor


def _result(
    loss: torch.Tensor,
    chosen_reward: torch.Tensor,
    rejected_reward: torch.Tensor,
    accuracy: torch.Tensor,
) -> PreferenceLossResult:
    return PreferenceLossResult(
        loss=loss,
        chosen_reward=chosen_reward.mean(),
        rejected_reward=rejected_reward.mean(),
        reward_margin=(chosen_reward - rejected_reward).mean(),
        accuracy=accuracy.mean(),
    )


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    *,
    beta: float = 0.1,
) -> PreferenceLossResult:
    """DPO loss from summed completion log-probs (chosen/rejected pairs)."""
    chosen_reward = beta * (policy_chosen - ref_chosen)
    rejected_reward = beta * (policy_rejected - ref_rejected)
    logits = chosen_reward - rejected_reward
    loss = -torch.nn.functional.logsigmoid(logits).mean()
    accuracy = (logits > 0).float()
    return _result(loss, chosen_reward, rejected_reward, accuracy)


def simpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    chosen_lengths: torch.Tensor,
    rejected_lengths: torch.Tensor,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> PreferenceLossResult:
    """SimPO loss from summed log-probs; rewards are length-normalized."""
    chosen_reward = beta * policy_chosen / chosen_lengths.clamp_min(1).float()
    rejected_reward = beta * policy_rejected / rejected_lengths.clamp_min(1).float()
    logits = (chosen_reward - rejected_reward) - gamma
    loss = -torch.nn.functional.logsigmoid(logits).mean()
    accuracy = (chosen_reward > rejected_reward).float()
    return _result(loss, chosen_reward, rejected_reward, accuracy)


def completion_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (summed logp, length) over completion tokens per sequence.

    ``completion_mask`` is aligned with ``input_ids`` (True on tokens whose
    log-prob counts — i.e. completion tokens, positions >= 1 after shift).
    """
    output = model(input_ids)
    logits = output.logits if hasattr(output, "logits") else output[0]
    logps = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    targets = input_ids[:, 1:]
    token_logps = logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = completion_mask[:, 1:].bool()
    summed = (token_logps * mask).sum(dim=1)
    lengths = mask.sum(dim=1)
    return summed, lengths


@dataclass(frozen=True)
class PreferenceConfig:
    """Hyperparameters for :func:`optimize_preference`."""

    method: str = "dpo"  # "dpo" | "simpo"
    beta: float = 0.1
    gamma: float = 0.5
    lr: float = 5e-3
    epochs: int = 20
    seed: int = 0


@dataclass
class PreferenceHistory:
    """Per-epoch preference metrics."""

    losses: list[float]
    margins: list[float]
    accuracies: list[float]


def optimize_preference(
    model: nn.Module,
    ref_model: nn.Module | None,
    chosen_ids: torch.Tensor,
    rejected_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    config: PreferenceConfig | None = None,
) -> PreferenceHistory:
    """Full-batch preference optimization on a fixed synthetic batch.

    ``chosen_ids``/``rejected_ids`` share prompts; ``completion_mask`` marks
    the completion span (same columns for both sequences).
    """
    cfg = config or PreferenceConfig()
    if cfg.method not in ("dpo", "simpo"):
        raise ValueError(f"unknown preference method: {cfg.method}")
    if cfg.method == "dpo" and ref_model is None:
        raise ValueError("DPO requires a reference model")
    torch.manual_seed(cfg.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    history = PreferenceHistory(losses=[], margins=[], accuracies=[])
    for _ in range(cfg.epochs):
        optimizer.zero_grad(set_to_none=True)
        pol_c, len_c = completion_logprobs(model, chosen_ids, completion_mask)
        pol_r, len_r = completion_logprobs(model, rejected_ids, completion_mask)
        if cfg.method == "dpo":
            assert ref_model is not None
            with torch.no_grad():
                ref_c, _ = completion_logprobs(ref_model, chosen_ids, completion_mask)
                ref_r, _ = completion_logprobs(ref_model, rejected_ids, completion_mask)
            result = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=cfg.beta)
        else:
            result = simpo_loss(
                pol_c, pol_r, len_c.float(), len_r.float(), beta=cfg.beta, gamma=cfg.gamma
            )
        result.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        history.losses.append(float(result.loss.item()))
        history.margins.append(float(result.reward_margin.item()))
        history.accuracies.append(float(result.accuracy.item()))
    return history

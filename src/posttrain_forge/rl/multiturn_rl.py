"""Observation-masked multi-turn RLVR trainer (GSPO or token-level GRPO).

Trajectories come from the deterministic gym in :mod:`agent_env`. Advantages
are group-relative per task (Dr. GRPO-style centering, no std division);
the token-level GRPO variant reuses ``token_level_loss`` from ``grpo.py``
while GSPO uses the sequence-level ratio from ``gspo.py``. Both losses are
computed ONLY over action tokens (``action_mask == 1``): prompt and
``<tool_response>`` observation tokens never receive gradients.

Reference/old-policy log-probs reuse the same weights via a snapshot copy on
CPU (on PEFT/GPU, ``reference_logprobs`` in gspo.py uses ``disable_adapter()``
so zero duplicate weights enter VRAM); autocast follows the SM<8.0 fp16 rule.
"""

from __future__ import annotations

import argparse
import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from posttrain_forge.data.templates import ByteTokenizer
from posttrain_forge.rl.agent_env import AgentTask, Trajectory, collect_episode, default_tasks
from posttrain_forge.rl.grpo import group_advantages, token_level_loss
from posttrain_forge.rl.gspo import autocast_and_scaler, gspo_loss


@dataclass(frozen=True)
class MultiturnConfig:
    """Hyperparameters for train_multiturn."""

    algorithm: str = "gspo"  # "gspo" | "grpo"
    steps: int = 8
    episodes_per_task: int = 2
    lr: float = 5e-3
    eps_low: float = 0.20
    eps_high: float = 0.28
    beta_kl: float = 0.0
    redundant_prob: float = 0.25
    seed: int = 0
    device: str = "cpu"


@dataclass
class MultiturnResult:
    """Training history and final-policy episode statistics."""

    history: list[dict[str, float]] = field(default_factory=list)
    final_win_rate_pct: float = 0.0
    avg_turns_to_solve: float = 0.0


def _masked_token_logps(
    model: nn.Module, input_ids: torch.Tensor, action_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token logps (shifted) and shifted action mask for a padded batch."""
    output = model(input_ids)
    logits = output.logits if hasattr(output, "logits") else output[0]
    logps = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    token_logps = logps.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return token_logps, action_mask[:, 1:].float()


def _pad(trajectories: list[Trajectory], pad_id: int = 260) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(t.input_ids) for t in trajectories)
    ids = torch.full((len(trajectories), max_len), pad_id, dtype=torch.long)
    masks = torch.zeros((len(trajectories), max_len), dtype=torch.long)
    for i, traj in enumerate(trajectories):
        ids[i, : len(traj.input_ids)] = torch.tensor(traj.input_ids)
        masks[i, : len(traj.action_mask)] = torch.tensor(traj.action_mask)
    return ids, masks


def train_multiturn(
    model: nn.Module,
    tasks: list[AgentTask] | None = None,
    config: MultiturnConfig | None = None,
) -> MultiturnResult:
    """Train *model* on gym trajectories with GSPO or token-level GRPO."""
    cfg = config or MultiturnConfig()
    if cfg.algorithm not in ("gspo", "grpo"):
        raise ValueError(f"unknown multiturn algorithm: {cfg.algorithm}")
    tasks = tasks or default_tasks()
    tokenizer = ByteTokenizer()
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    result = MultiturnResult()
    device = cfg.device
    autocast_ctx, scaler = autocast_and_scaler(device)
    for step in range(cfg.steps):
        trajectories: list[Trajectory] = []
        for task in tasks:
            for _ in range(cfg.episodes_per_task):
                trajectories.append(
                    collect_episode(task, tokenizer, rng=rng, redundant_prob=cfg.redundant_prob)
                )
        rewards = torch.tensor([t.reward for t in trajectories], dtype=torch.float32).view(
            len(tasks), cfg.episodes_per_task
        )
        advantage_variant = "grpo" if cfg.algorithm == "grpo" else "dr_grpo"
        advantages = group_advantages(rewards, advantage_variant).reshape(-1)
        input_ids, action_mask = _pad(trajectories)
        input_ids, action_mask = input_ids.to(device), action_mask.to(device)
        advantages = advantages.to(device)
        with autocast_ctx:
            policy_logps, shifted_mask = _masked_token_logps(model, input_ids, action_mask)
        old_model = copy.deepcopy(model).eval()
        with torch.no_grad(), autocast_ctx:
            old_logps, _ = _masked_token_logps(old_model, input_ids, action_mask)
        del old_model
        if cfg.algorithm == "gspo":
            loss = gspo_loss(
                policy_logps,
                old_logps.detach(),
                advantages,
                shifted_mask,
                eps_low=cfg.eps_low,
                eps_high=cfg.eps_high,
            )
        else:
            adv_tokens = advantages.unsqueeze(1).expand_as(policy_logps)
            loss = token_level_loss(
                policy_logps,
                old_logps.detach(),
                adv_tokens,
                shifted_mask,
                eps_low=cfg.eps_low,
                eps_high=cfg.eps_high,
            )
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and device == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
        wins = [t for t in trajectories if t.success]
        result.history.append(
            {
                "step": float(step),
                "mean_reward": float(rewards.mean().item()),
                "win_rate": len(wins) / len(trajectories),
                "avg_turns": float(np.mean([t.turns_used for t in trajectories])),
                "redundant_calls": float(sum(t.redundant_calls for t in trajectories)),
                "loss": float(loss.item()),
            }
        )
    if result.history:
        last = result.history[-1]
        result.final_win_rate_pct = 100.0 * last["win_rate"]
        result.avg_turns_to_solve = last["avg_turns"]
    return result


def main(argv: list[str] | None = None) -> int:
    """CPU smoke: train the tiny LM on gym trajectories (GSPO or GRPO)."""
    parser = argparse.ArgumentParser(description="Multi-turn RLVR smoke training.")
    parser.add_argument("--algorithm", default="gspo", choices=["gspo", "grpo"])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig

    torch.manual_seed(args.seed)
    model = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=512))
    result = train_multiturn(
        model,
        config=MultiturnConfig(algorithm=args.algorithm, steps=args.steps, seed=args.seed),
    )
    first, last = result.history[0], result.history[-1]
    print(
        f"multiturn[{args.algorithm}]: reward {first['mean_reward']:.3f} -> "
        f"{last['mean_reward']:.3f} | win_rate={result.final_win_rate_pct:.1f}% "
        f"avg_turns={result.avg_turns_to_solve:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

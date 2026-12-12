"""Critic-free RLVR: GRPO, Dr. GRPO, and DAPO in pure PyTorch.

Per step: sample G completions per prompt from the rollout policy, score
them with a verifiable reward, form group-relative advantages, then update
with a token-level clipped surrogate. DAPO adds dynamic sampling (skip
zero-variance groups) and asymmetric clip-higher bounds; Dr. GRPO removes
the unstable group-std division and length bias; the Schulman k3 estimator
gives a non-negative KL. Rollout-vs-trainer logp drift is logged per step.
"""

from __future__ import annotations

import argparse
import copy
import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

RewardFn = Callable[[list[int], list[int]], float]  # (prompt_ids, completion_ids) -> reward
CSV_COLUMNS = [
    "step",
    "variant",
    "mean_reward",
    "kl_divergence",
    "policy_entropy",
    "filtered_group_ratio",
    "drift_max",
    "drift_mean",
    "loss",
]


def k3_kl(logp_ref: torch.Tensor, logp_policy: torch.Tensor) -> torch.Tensor:
    """Schulman k3 KL estimator: exp(r) - r - 1 with r = logp_ref - logp_policy.

    Always >= 0 in exact arithmetic, and exactly 0 when policy == ref.
    """
    log_ratio = logp_ref - logp_policy
    return torch.exp(log_ratio) - log_ratio - 1.0


def group_advantages(rewards: torch.Tensor, variant: str, *, eps: float = 1e-4) -> torch.Tensor:
    """Group-relative advantages for rewards shaped (n_prompts, group_size).

    GRPO divides by group std; Dr. GRPO / DAPO use the raw centered reward
    (no unstable std division — "debiasing" identifier in the Dr. GRPO paper).
    """
    if variant not in ("grpo", "dr_grpo", "dapo"):
        raise ValueError(f"unknown GRPO variant: {variant}")
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    if variant == "grpo":
        return centered / (rewards.std(dim=1, keepdim=True, unbiased=False) + eps)
    return centered


def zero_variance_groups(rewards: torch.Tensor) -> torch.Tensor:
    """Boolean mask (per prompt) of groups whose rewards are all identical."""
    return (rewards.max(dim=1).values - rewards.min(dim=1).values) == 0


def token_level_loss(
    logp_policy: torch.Tensor,
    logp_rollout: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    logp_ref: torch.Tensor | None = None,
    beta_kl: float = 0.0,
) -> torch.Tensor:
    """Asymmetric-clip token-level surrogate loss, averaged over masked tokens.

    ``[1 - eps_low, 1 + eps_high]`` clipping (DAPO clip-higher) raises the
    ceiling so low-probability tokens can move up without entropy collapse;
    averaging over all tokens (not per-sequence) removes length bias.
    """
    ratio = torch.exp(logp_policy - logp_rollout)
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    per_token = -torch.minimum(ratio * advantages, clipped * advantages)
    if beta_kl > 0 and logp_ref is not None:
        per_token = per_token + beta_kl * k3_kl(logp_ref, logp_policy)
    mask = token_mask.float()
    denom = mask.sum().clamp_min(1.0)
    return (per_token * mask).sum() / denom


@dataclass(frozen=True)
class GRPOConfig:
    """Hyperparameters for :func:`run_grpo`."""

    variant: str = "dapo"  # "grpo" | "dr_grpo" | "dapo"
    steps: int = 10
    group_size: int = 8
    lr: float = 5e-3
    eps_low: float = 0.20
    eps_high: float = 0.28
    beta_kl: float = 0.0
    temperature: float = 1.0
    max_new_tokens: int = 8
    epochs_per_step: int = 1
    max_grad_norm: float = 1.0
    seed: int = 0
    candidate_ids: tuple[int, ...] | None = None  # restrict sampling (smoke)


@dataclass
class GRPOResult:
    """Per-step telemetry rows from :func:`run_grpo`."""

    history: list[dict[str, float]] = field(default_factory=list)


def _token_logps(model: nn.Module, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token logps for targets (shifted) and token-mean entropy."""
    output = model(input_ids)
    logits = output.logits if hasattr(output, "logits") else output[0]
    logps = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    token_logps = logps.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    probs = torch.softmax(logits[:, :-1].float(), dim=-1)
    entropy = -(probs * logps).sum(dim=-1)
    return token_logps, entropy


def _generate(
    model: nn.Module,
    prompts: torch.Tensor,
    config: GRPOConfig,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample completions; return (completions, rollout logps, repeated prompts)."""
    n_prompts, prompt_len = prompts.shape
    sequences = prompts.repeat_interleave(config.group_size, dim=0)
    completions: list[torch.Tensor] = []
    rollout_logps: list[torch.Tensor] = []
    current = sequences
    with torch.no_grad():
        for _ in range(config.max_new_tokens):
            output = model(current)
            logits = output.logits if hasattr(output, "logits") else output[0]
            next_logits = logits[:, -1, :].float()
            # Rollout logps are recorded under the FULL policy distribution
            # (same measure the trainer uses), so drift telemetry compares
            # like-with-like even when sampling is candidate-restricted.
            full_logps = torch.log_softmax(next_logits, dim=-1)
            if config.candidate_ids is not None:
                allowed = torch.full_like(next_logits, float("-inf"))
                allowed[:, list(config.candidate_ids)] = next_logits[:, list(config.candidate_ids)]
                next_logits = allowed
            logps = full_logps
            if config.temperature <= 0:
                token = logps.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(next_logits / config.temperature, dim=-1)
                token = torch.multinomial(probs, 1, generator=generator)
            rollout_logps.append(logps.gather(-1, token).squeeze(-1))
            completions.append(token)
            current = torch.cat([current, token], dim=1)
    return (
        torch.cat(completions, dim=1),
        torch.stack(rollout_logps, dim=1),
        sequences,
    )


def run_grpo(
    model: nn.Module,
    prompts: torch.Tensor,
    reward_fn: RewardFn,
    config: GRPOConfig | None = None,
) -> GRPOResult:
    """Run critic-free GRPO-family training; logs drift/KL/entropy per step."""
    cfg = config or GRPOConfig()
    if cfg.variant not in ("grpo", "dr_grpo", "dapo"):
        raise ValueError(f"unknown GRPO variant: {cfg.variant}")
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    ref_model = copy.deepcopy(model).eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    prompt_len = prompts.shape[1]
    result = GRPOResult()
    for step in range(cfg.steps):
        completions, rollout_logps, rolled_prompts = _generate(model, prompts, cfg, generator)
        rewards_list: list[float] = []
        for row_p, row_c in zip(rolled_prompts.tolist(), completions.tolist(), strict=True):
            rewards_list.append(float(reward_fn(row_p, row_c)))
        rewards = torch.tensor(rewards_list, dtype=torch.float32).view(
            prompts.shape[0], cfg.group_size
        )
        filtered = zero_variance_groups(rewards)
        filtered_ratio = float(filtered.float().mean().item())
        advantages = group_advantages(rewards, cfg.variant).reshape(-1)
        if cfg.variant == "dapo":  # dynamic sampling: drop zero-variance groups
            group_of_row = torch.arange(rewards.numel()) // cfg.group_size
            advantages = torch.where(
                filtered[group_of_row], torch.zeros_like(advantages), advantages
            )
        full_ids = torch.cat([rolled_prompts, completions], dim=1)
        token_mask = torch.zeros_like(full_ids, dtype=torch.bool)
        token_mask[:, prompt_len:] = True
        if cfg.variant == "dapo":
            row_active = ~filtered[group_of_row]
            token_mask = token_mask & row_active.unsqueeze(1)
        row = {
            "step": float(step),
            "mean_reward": float(rewards.mean().item()),
            "filtered_group_ratio": filtered_ratio,
            "kl_divergence": 0.0,
            "policy_entropy": 0.0,
            "drift_max": 0.0,
            "drift_mean": 0.0,
            "loss": 0.0,
        }
        if float(token_mask.float().sum().item()) == 0.0:
            result.history.append(row)  # all groups filtered: clean no-op step
            continue
        adv_tokens = advantages.unsqueeze(1).expand_as(rollout_logps)
        for _ in range(cfg.epochs_per_step):
            policy_logps_all, entropy_all = _token_logps(model, full_ids)
            policy_logps = policy_logps_all[:, prompt_len - 1 :]
            drift = (rollout_logps - policy_logps).detach().abs()
            mask_tokens = token_mask[:, prompt_len:]
            if float(mask_tokens.float().sum().item()) > 0:
                row["drift_max"] = float(drift[mask_tokens].max().item())
                row["drift_mean"] = float(drift[mask_tokens].mean().item())
                row["policy_entropy"] = float(
                    entropy_all[:, prompt_len - 1 :][mask_tokens].mean().item()
                )
            logp_ref = None
            if cfg.beta_kl > 0:
                with torch.no_grad():
                    ref_logps_all, _ = _token_logps(ref_model, full_ids)
                logp_ref = ref_logps_all[:, prompt_len - 1 :]
                row["kl_divergence"] = float(
                    k3_kl(logp_ref, policy_logps.detach())[mask_tokens].mean().item()
                )
            loss = token_level_loss(
                policy_logps,
                rollout_logps,
                adv_tokens,
                mask_tokens.float(),
                eps_low=cfg.eps_low,
                eps_high=cfg.eps_high,
                logp_ref=logp_ref,
                beta_kl=cfg.beta_kl,
            )
            row["loss"] = float(loss.item())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()
        result.history.append(row)
    return result


def write_csv(history: Sequence[dict[str, float]], variant: str, path: Path) -> Path:
    """Write GRPO telemetry rows to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in history:
            writer.writerow(
                {
                    "step": int(row["step"]),
                    "variant": variant,
                    "mean_reward": round(row["mean_reward"], 6),
                    "kl_divergence": round(row["kl_divergence"], 6),
                    "policy_entropy": round(row["policy_entropy"], 6),
                    "filtered_group_ratio": round(row["filtered_group_ratio"], 6),
                    "drift_max": round(row["drift_max"], 6),
                    "drift_mean": round(row["drift_mean"], 6),
                    "loss": round(row["loss"], 6),
                }
            )
    return path


def _smoke_reward_fn(targets: dict[tuple[int, ...], list[int]]) -> RewardFn:
    def reward(prompt_ids: list[int], completion_ids: list[int]) -> float:
        key = tuple(tok for tok in prompt_ids if tok != 260)
        target = targets.get(key)
        if target is None:
            return 0.0
        matches = sum(1 for got, want in zip(completion_ids, target, strict=False) if got == want)
        return matches / max(1, len(target))

    return reward


def main(argv: list[str] | None = None) -> int:
    """CPU smoke: digit-answer RLVR with restricted candidate sampling."""
    parser = argparse.ArgumentParser(description="GRPO-family RLVR smoke run.")
    parser.add_argument("--smoke", action="store_true", help="Run the tiny CPU smoke")
    parser.add_argument("--variant", default="dapo", choices=["grpo", "dr_grpo", "dapo"])
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="benchmarks/results/grpo_dpo_runs.csv")
    args = parser.parse_args(argv)
    from posttrain_forge.data.templates import ByteTokenizer
    from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig

    tokenizer = ByteTokenizer()
    questions = ["2+2=", "3*3=", "9-4=", "10/2="]
    answers = ["4", "9", "5", "5"]
    prompts_list = [tokenizer.encode(q) for q in questions]
    targets = {
        tuple(prompt): tokenizer.encode(ans) + [259]
        for prompt, ans in zip(prompts_list, answers, strict=True)
    }
    max_prompt_len = max(len(p) for p in prompts_list)
    prompts = torch.full((len(prompts_list), max_prompt_len), 260, dtype=torch.long)
    for i, prompt in enumerate(prompts_list):
        prompts[i, : len(prompt)] = torch.tensor(prompt)
    torch.manual_seed(args.seed)
    model = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=128))
    candidate_ids = tuple(list(range(48, 58)) + [259])  # digits + <|end|>
    cfg = GRPOConfig(
        variant=args.variant,
        steps=args.steps,
        group_size=8,
        lr=5e-3,
        beta_kl=0.01,
        max_new_tokens=2,
        seed=args.seed,
        candidate_ids=candidate_ids,
    )
    result = run_grpo(model, prompts, _smoke_reward_fn(targets), cfg)
    path = write_csv(result.history, args.variant, Path(args.output))
    first, last = result.history[0], result.history[-1]
    print(
        f"grpo[{args.variant}]: mean_reward {first['mean_reward']:.3f} -> "
        f"{last['mean_reward']:.3f} | final kl={last['kl_divergence']:.4f} "
        f"entropy={last['policy_entropy']:.3f} filtered={last['filtered_group_ratio']:.2f} "
        f"drift_max={last['drift_max']:.2e}"
    )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

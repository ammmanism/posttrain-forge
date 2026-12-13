"""RL post-training: verifiable rewards, DPO/SimPO, and GRPO-family RLVR."""

from posttrain_forge.rl.grpo import GRPOConfig, run_grpo
from posttrain_forge.rl.gspo import gspo_loss, resolve_precision, sequence_importance_ratio
from posttrain_forge.rl.multiturn_rl import MultiturnConfig, train_multiturn
from posttrain_forge.rl.orpo import optimize_orpo, orpo_loss
from posttrain_forge.rl.preference import dpo_loss, optimize_preference, simpo_loss
from posttrain_forge.rl.rewards import (
    evaluate_candidate,
    math_reward,
    score_math_response,
    screen_code,
)

__all__ = [
    "GRPOConfig",
    "MultiturnConfig",
    "dpo_loss",
    "evaluate_candidate",
    "gspo_loss",
    "math_reward",
    "optimize_orpo",
    "optimize_preference",
    "orpo_loss",
    "resolve_precision",
    "run_grpo",
    "score_math_response",
    "screen_code",
    "sequence_importance_ratio",
    "simpo_loss",
    "train_multiturn",
]

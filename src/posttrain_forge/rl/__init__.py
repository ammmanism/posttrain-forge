"""RL post-training: verifiable rewards, DPO/SimPO, and GRPO-family RLVR."""

from posttrain_forge.rl.grpo import GRPOConfig, run_grpo
from posttrain_forge.rl.preference import dpo_loss, optimize_preference, simpo_loss
from posttrain_forge.rl.rewards import (
    evaluate_candidate,
    math_reward,
    score_math_response,
    screen_code,
)

__all__ = [
    "GRPOConfig",
    "dpo_loss",
    "evaluate_candidate",
    "math_reward",
    "optimize_preference",
    "run_grpo",
    "score_math_response",
    "screen_code",
    "simpo_loss",
]

"""On-policy distillation package (reverse-KL estimators, T4-friendly)."""

from posttrain_forge.distill.opd import (
    OPDConfig,
    distill_fixed_batch,
    full_reverse_kl,
    opd_reinforce_loss,
    reverse_kl_estimate,
    token_entropy,
    topk_reverse_kl,
    train_opd,
)

__all__ = [
    "OPDConfig",
    "distill_fixed_batch",
    "full_reverse_kl",
    "opd_reinforce_loss",
    "reverse_kl_estimate",
    "token_entropy",
    "topk_reverse_kl",
    "train_opd",
]

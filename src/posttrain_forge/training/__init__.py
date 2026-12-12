"""Training layer: TinyCausalLM, micro-pretraining, SFT, and PEFT ablation."""

from posttrain_forge.training.pretrain import (
    TrainConfig,
    TrainResult,
    lr_at_step,
    train_causal_lm,
)
from posttrain_forge.training.sft import build_sft_batches, train_sft
from posttrain_forge.training.tiny_lm import (
    TinyCausalLM,
    TinyLMConfig,
    count_parameters,
)

__all__ = [
    "TinyCausalLM",
    "TinyLMConfig",
    "TrainConfig",
    "TrainResult",
    "build_sft_batches",
    "count_parameters",
    "lr_at_step",
    "train_causal_lm",
    "train_sft",
]

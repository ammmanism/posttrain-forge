"""GSPO ratio exactness/stability, T4 precision policy, ORPO monotonicity."""

from __future__ import annotations

import inspect
import math

import pytest

torch = pytest.importorskip("torch")

from posttrain_forge.rl import orpo as orpo_module  # noqa: E402
from posttrain_forge.rl.gspo import (  # noqa: E402
    resolve_precision,
    sequence_importance_ratio,
    simulate_precision_noise,
)
from posttrain_forge.rl.orpo import ORPOConfig, optimize_orpo, orpo_loss  # noqa: E402
from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig  # noqa: E402


def test_sequence_ratio_matches_hand_calculation() -> None:
    logp_policy = torch.tensor([[0.0, -1.0, -2.0], [0.0, 0.0, 0.0]])
    logp_old = torch.tensor([[-0.6, -1.2, -1.6], [0.0, 0.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    ratios = sequence_importance_ratio(logp_policy, logp_old, mask)
    expected_first = math.exp((0.6 + 0.2 - 0.4) / 3.0)
    assert float(ratios[0]) == pytest.approx(expected_first)
    assert float(ratios[1]) == pytest.approx(1.0)


def test_sequence_ratio_finite_long_sequences() -> None:
    generator = torch.Generator().manual_seed(0)
    logp_policy = torch.randn(4, 4096, generator=generator)
    logp_old = torch.randn(4, 4096, generator=generator)
    mask = torch.ones(4, 4096)
    ratios = sequence_importance_ratio(logp_policy, logp_old, mask)
    assert torch.isfinite(ratios).all()
    assert bool(((ratios > 0) & (ratios < 10)).all())


def test_gspo_stability_beats_token_grpo_under_noise() -> None:
    stats = simulate_precision_noise(n_sequences=64, seq_len=128, seed=0)
    assert stats["gspo"]["importance_ratio_std"] < stats["grpo"]["importance_ratio_std"] / 4
    assert stats["gspo"]["clipped_fraction"] <= stats["grpo"]["clipped_fraction"]
    assert stats["gspo"]["precision_noise_stability"] > stats["grpo"]["precision_noise_stability"]


def test_precision_policy_t4_sm75() -> None:
    t4 = resolve_precision("cuda", (7, 5))
    assert t4 == {"dtype": "float16", "attn_implementation": "sdpa", "use_grad_scaler": True}
    a100 = resolve_precision("cuda", (8, 0))
    assert a100["dtype"] == "bfloat16" and a100["use_grad_scaler"] is False
    assert resolve_precision("cpu")["dtype"] == "float32"


def test_orpo_takes_no_reference_model() -> None:
    params = set(inspect.signature(optimize_orpo).parameters)
    assert not any("ref" in name for name in params)
    assert not hasattr(orpo_module, "reference_logprobs")


def test_orpo_equal_pair_odds_loss_is_log2() -> None:
    logps = torch.tensor([-10.0])
    result = orpo_loss(logps, logps.clone(), torch.tensor([5.0]), torch.tensor([5.0]))
    assert float(result.odds_loss.item()) == pytest.approx(math.log(2.0))
    assert float(result.accuracy.item()) == 0.0


def _preference_batch():
    from posttrain_forge.data.templates import ByteTokenizer

    tokenizer = ByteTokenizer()
    prefix = tokenizer.encode("<|user|>\nHi?\n<|assistant|>\n")
    chosen = torch.tensor([prefix + tokenizer.encode("Yes!") + [259]])
    rejected = torch.tensor([prefix + tokenizer.encode("No!!") + [259]])
    mask = torch.zeros(1, len(prefix) + 5, dtype=torch.bool)
    mask[0, len(prefix) :] = True
    return chosen, rejected, mask


def test_orpo_training_monotonic_and_margin_widens() -> None:
    chosen, rejected, mask = _preference_batch()
    torch.manual_seed(0)
    model = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=128))
    history = optimize_orpo(model, chosen, rejected, mask, ORPOConfig(epochs=25, lr=5e-3))
    assert history.losses[-1] < history.losses[0]
    assert all(
        later <= earlier + 1e-9
        for earlier, later in zip(history.losses, history.losses[1:], strict=False)
    )
    assert history.margins[-1] > history.margins[0]
    assert history.sft_losses[-1] < history.sft_losses[0]

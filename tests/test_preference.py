"""DPO and SimPO: monotonic loss decrease and widening reward margins."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from posttrain_forge.data.templates import ByteTokenizer  # noqa: E402
from posttrain_forge.rl.preference import (  # noqa: E402
    PreferenceConfig,
    dpo_loss,
    optimize_preference,
    simpo_loss,
)
from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig  # noqa: E402


def _preference_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokenizer = ByteTokenizer()
    prefix = tokenizer.encode("<|user|>\nHi?\n<|assistant|>\n")
    chosen = prefix + tokenizer.encode("Yes!") + [259]
    rejected = prefix + tokenizer.encode("No!!") + [259]
    assert len(chosen) == len(rejected)
    mask = torch.zeros(1, len(chosen), dtype=torch.bool)
    mask[0, len(prefix) :] = True
    return (
        torch.tensor([chosen], dtype=torch.long),
        torch.tensor([rejected], dtype=torch.long),
        mask,
    )


@pytest.mark.parametrize("method", ["dpo", "simpo"])
def test_preference_loss_monotonic_and_margin_widens(method: str) -> None:
    chosen, rejected, mask = _preference_batch()
    torch.manual_seed(0)
    model = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=128))
    ref = copy.deepcopy(model).eval()
    config = PreferenceConfig(
        method=method,
        epochs=30,
        lr=5e-3,
        beta=0.1 if method == "dpo" else 2.0,
        gamma=0.5,
    )
    history = optimize_preference(
        model, ref if method == "dpo" else None, chosen, rejected, mask, config
    )
    assert history.losses[-1] < history.losses[0]
    assert all(
        later <= earlier + 1e-9
        for earlier, later in zip(history.losses, history.losses[1:], strict=False)
    )
    assert history.margins[-1] > history.margins[0]
    assert history.accuracies[-1] == 1.0


def test_dpo_loss_zero_at_reference() -> None:
    logps = torch.tensor([-10.0, -12.0], requires_grad=True)
    result = dpo_loss(logps[0:1], logps[1:2], logps[0:1].detach(), logps[1:2].detach())
    assert float(result.loss.item()) == pytest.approx(torch.log(torch.tensor(2.0)).item(), abs=1e-6)
    assert float(result.reward_margin.item()) == 0.0


def test_simpo_length_normalization() -> None:
    # Same summed logp over longer completion -> smaller reward in SimPO.
    result = simpo_loss(
        torch.tensor([-4.0]),
        torch.tensor([-4.0]),
        torch.tensor([2.0]),
        torch.tensor([8.0]),
        beta=2.0,
        gamma=0.5,
    )
    assert float(result.chosen_reward.item()) == pytest.approx(-4.0)
    assert float(result.rejected_reward.item()) == pytest.approx(-1.0)

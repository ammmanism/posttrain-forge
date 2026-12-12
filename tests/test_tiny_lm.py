"""TinyCausalLM forward/backward and assistant-mask gradient checks."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from posttrain_forge.data.templates import (  # noqa: E402
    IGNORE_INDEX,
    ByteTokenizer,
    Message,
    build_example,
)
from posttrain_forge.training.tiny_lm import (  # noqa: E402
    TinyCausalLM,
    TinyLMConfig,
    count_parameters,
)


def _model() -> TinyCausalLM:
    torch.manual_seed(0)
    return TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=64, d_model=32, n_heads=2))


def test_forward_loss_and_gradient_are_finite() -> None:
    model = _model()
    tokens = torch.randint(0, 261, (2, 12))
    output = model(tokens, labels=tokens)
    assert output.logits.shape == (2, 12, 261)
    assert output.loss is not None and torch.isfinite(output.loss)
    output.loss.backward()
    grad = model.token_embedding.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert float(grad.abs().sum()) > 0.0
    assert 0 < count_parameters(model, trainable_only=True) <= count_parameters(model)


def test_causal_mask_blocks_future_tokens() -> None:
    model = _model().eval()
    tokens = torch.randint(0, 261, (1, 10))
    changed = tokens.clone()
    changed[0, -1] = (changed[0, -1] + 1) % 261
    with torch.no_grad():
        before = model(tokens).logits
        after = model(changed).logits
    assert float((before[:, :-1] - after[:, :-1]).abs().max()) < 1e-6


def test_assistant_masked_positions_get_zero_gradient() -> None:
    model = _model()
    example = build_example(
        [Message("user", "Hi?"), Message("assistant", "Hello!")], ByteTokenizer()
    )
    ids = torch.tensor([example.input_ids], dtype=torch.long)
    labels = torch.tensor([example.labels], dtype=torch.long)
    output = model(ids, labels=labels)
    assert output.loss is not None
    logits = output.logits.detach().clone().requires_grad_(True)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 261),
        labels[:, 1:].reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    loss.backward()
    target_masked = labels[:, 1:].reshape(-1) == IGNORE_INDEX
    grad_at_targets = logits.grad[:, :-1].reshape(-1, 261)  # type: ignore[union-attr]
    masked_grad = grad_at_targets[target_masked]
    supervised_grad = grad_at_targets[~target_masked]
    assert float(masked_grad.abs().max()) == 0.0
    assert float(supervised_grad.abs().sum()) > 0.0

"""OPD reverse-KL exactness, top-k approximation, distillation monotonicity."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from posttrain_forge.data.templates import ByteTokenizer  # noqa: E402
from posttrain_forge.distill.opd import (  # noqa: E402
    OPDConfig,
    distill_fixed_batch,
    full_reverse_kl,
    opd_reinforce_loss,
    reverse_kl_estimate,
    token_entropy,
    topk_reverse_kl,
    train_opd,
)
from posttrain_forge.training.sft import build_sft_batches, tiny_conversations  # noqa: E402
from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig  # noqa: E402


def test_reverse_kl_zero_when_student_equals_teacher() -> None:
    logits = torch.randn(2, 5, 261)
    assert float(full_reverse_kl(logits, logits.clone())) == pytest.approx(0.0, abs=1e-6)
    assert float(topk_reverse_kl(logits, logits.clone(), k=64)) == pytest.approx(0.0, abs=1e-6)
    logps = torch.log_softmax(logits, dim=-1)
    assert float(reverse_kl_estimate(logps, logps.clone())) == 0.0
    assert float(opd_reinforce_loss(logps, logps.clone())) == pytest.approx(0.0, abs=1e-6)


def test_topk_approximates_full_reverse_kl() -> None:
    generator = torch.Generator().manual_seed(0)
    teacher_logits = torch.randn(3, 7, 261, generator=generator) * 3.0
    student_logits = teacher_logits + torch.randn(3, 7, 261, generator=generator) * 0.5
    full = float(full_reverse_kl(student_logits, teacher_logits))
    approx = float(topk_reverse_kl(student_logits, teacher_logits, k=64))
    assert full > 0
    assert abs(approx - full) < 0.05 * (1.0 + abs(full))


def _trained_teacher_and_student() -> tuple[TinyCausalLM, TinyCausalLM, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    base = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=256))
    batches = build_sft_batches(tiny_conversations(), ByteTokenizer(), seq_len=64, batch_size=4)
    ids, labels = batches[0]
    teacher = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=256))
    teacher.load_state_dict(base.state_dict())
    opt = torch.optim.AdamW(teacher.parameters(), lr=8e-3)
    for _ in range(80):
        opt.zero_grad()
        loss = teacher(ids, labels=labels).loss
        assert loss is not None
        loss.backward()
        opt.step()
    student = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=256))
    student.load_state_dict(base.state_dict())
    mask = (labels != -100).long()
    return teacher, student, ids, mask


@pytest.mark.parametrize("estimator", ["topk", "reinforce"])
def test_distill_fixed_batch_reduces_kl(estimator: str) -> None:
    teacher, student, ids, mask = _trained_teacher_and_student()
    history = distill_fixed_batch(
        student, teacher, ids, mask, steps=30, lr=5e-3, estimator=estimator
    )
    assert history[-1] < history[0]
    assert history[-1] < 0.8 * history[0]


def test_train_opd_smoke_and_entropy_guard() -> None:
    torch.manual_seed(0)
    student = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=128))
    teacher = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=128))
    tokenizer = ByteTokenizer()
    prompts = torch.tensor([tokenizer.encode("2+2="), tokenizer.encode("3+3=")], dtype=torch.long)
    # Pad both prompts to same length with pad id 260.
    padded = torch.full((2, prompts.shape[1]), 260, dtype=torch.long)
    for i in range(2):
        row = tokenizer.encode(["2+2=", "3+3="][i])
        padded[i, : len(row)] = torch.tensor(row)
    history = train_opd(
        student,
        teacher,
        padded,
        OPDConfig(
            steps=3,
            max_new_tokens=4,
            candidate_ids=tuple(list(range(48, 58)) + [259]),
            entropy_floor=0.0,
        ),
    )
    assert len(history.kl_estimates) == 3
    assert len(history.entropies) == 3
    assert all(torch.isfinite(torch.tensor(h)) for h in history.entropies)


def test_token_entropy_finite() -> None:
    logits = torch.randn(2, 3, 261)
    entropy = float(token_entropy(logits))
    assert 0.0 < entropy <= float(torch.log(torch.tensor(261.0)))

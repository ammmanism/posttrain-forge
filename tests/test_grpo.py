"""GRPO-family invariants: k3 KL, advantages, clip-higher, dynamic sampling."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from posttrain_forge.data.templates import ByteTokenizer  # noqa: E402
from posttrain_forge.rl.grpo import (  # noqa: E402
    GRPOConfig,
    group_advantages,
    k3_kl,
    run_grpo,
    token_level_loss,
    zero_variance_groups,
)
from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_k3_kl_nonnegative_and_zero_at_reference() -> None:
    equal = torch.tensor([0.3, -1.7, 2.0])
    assert float(k3_kl(equal, equal).abs().max()) == 0.0
    ratios = torch.linspace(-5.0, 5.0, 401)
    values = k3_kl(torch.zeros_like(ratios), -ratios)  # logp_ref - logp_policy = ratios
    assert float(values.min()) >= 0.0
    random_a = torch.randn(256)
    random_b = torch.randn(256)
    assert float(k3_kl(random_a, random_b).min()) >= 0.0


def test_group_advantages_variants() -> None:
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    dr = group_advantages(rewards, "dr_grpo")
    assert torch.allclose(dr[0], torch.tensor([0.75, -0.25, -0.25, -0.25]))
    grpo = group_advantages(rewards, "grpo")
    assert float(grpo[0].mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(grpo[0].std(unbiased=False)) == pytest.approx(1.0, abs=1e-3)
    with pytest.raises(ValueError, match="unknown GRPO variant"):
        group_advantages(rewards, "ppo")


def test_clip_higher_asymmetric_bounds() -> None:
    # ratio = exp(0.5) ~= 1.65 with positive advantage: clip at 1.28 (DAPO
    # eps_high=0.28), not 1.20 -> loss = -1.28 * A.
    logp_policy = torch.tensor([[0.5]], requires_grad=True)
    loss = token_level_loss(
        logp_policy,
        torch.zeros(1, 1),
        torch.ones(1, 1),
        torch.ones(1, 1),
        eps_low=0.20,
        eps_high=0.28,
    )
    assert float(loss.item()) == pytest.approx(-1.28, abs=1e-5)


def test_zero_variance_detection() -> None:
    rewards = torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert zero_variance_groups(rewards).tolist() == [True, True, False]


def _prompts() -> torch.Tensor:
    tokenizer = ByteTokenizer()
    rows = [tokenizer.encode(text) for text in ("2+2=", "3*3=")]
    width = max(len(r) for r in rows)
    prompts = torch.full((2, width), 260, dtype=torch.long)
    for i, row in enumerate(rows):
        prompts[i, : len(row)] = torch.tensor(row)
    return prompts


def test_dapo_dynamic_sampling_all_filtered_no_nan() -> None:
    torch.manual_seed(0)
    model = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=128))
    before = [p.detach().clone() for p in model.parameters()]
    result = run_grpo(
        model,
        _prompts(),
        lambda prompt, completion: 1.0,  # every group all-ones -> all filtered
        GRPOConfig(variant="dapo", steps=2, group_size=4, max_new_tokens=2, seed=0),
    )
    assert [row["filtered_group_ratio"] for row in result.history] == [1.0, 1.0]
    assert all(row["loss"] == 0.0 for row in result.history)
    for param, previous in zip(model.parameters(), before, strict=True):
        assert torch.equal(param.detach(), previous)  # clean no-op step
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()


def test_grpo_smoke_and_plot_under_15s(tmp_path: Path) -> None:
    """GRPO smoke + plot compute <15s (in-process; subprocess imports flake).

    Fresh subprocesses pay a full torch import each (~6s+ on slow Windows
    hosts, worse under full-suite load), measuring interpreter startup rather
    than compute. The CLI entrypoint is exercised in-process by
    test_entrypoints.py::test_grpo_main_smoke_writes_csv.
    """
    import importlib.util

    from posttrain_forge.rl.grpo import main as grpo_main

    start = time.perf_counter()
    csv_path = tmp_path / "grpo_dpo_runs.csv"
    png_path = tmp_path / "curves.png"
    assert grpo_main(["--smoke", "--steps", "6", "--output", str(csv_path)]) == 0
    assert csv_path.is_file() and csv_path.stat().st_size > 0
    spec = importlib.util.spec_from_file_location(
        "plot_rl_curves", REPO_ROOT / "scripts" / "plot_rl_curves.py"
    )
    assert spec is not None and spec.loader is not None
    plot_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot_module)
    assert plot_module.main(["--csv", str(csv_path), "--out", str(png_path)]) == 0
    assert png_path.is_file() and png_path.stat().st_size > 0
    assert time.perf_counter() - start < 15.0

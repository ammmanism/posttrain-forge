"""Multi-turn gym: env mechanics, observation masking, trainer, plot e2e."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from posttrain_forge.data.templates import ByteTokenizer  # noqa: E402
from posttrain_forge.rl.agent_env import (  # noqa: E402
    collect_episode,
    default_tasks,
    safe_calculate,
)
from posttrain_forge.rl.multiturn_rl import MultiturnConfig, train_multiturn  # noqa: E402
from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_safe_calculate_ast_only() -> None:
    assert safe_calculate("17*6+3") == 105.0
    assert safe_calculate("(94-58)/4") == 9.0
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hi')")


def test_all_gym_tasks_succeed() -> None:
    tokenizer = ByteTokenizer()
    for task in default_tasks():
        traj = collect_episode(task, tokenizer, rng=random.Random(0), redundant_prob=0.0)
        assert traj.success, task.id
        assert traj.reward == 1.0
        assert traj.turns_used <= 5


def test_redundant_calls_penalized_and_counted() -> None:
    task = [t for t in default_tasks() if t.kind == "tool_math"][0]
    traj = collect_episode(task, ByteTokenizer(), rng=random.Random(0), redundant_prob=1.0)
    assert traj.success
    assert traj.redundant_calls == 1
    assert traj.reward == pytest.approx(0.95)


def test_action_mask_zeros_observation_gradients() -> None:
    task = [t for t in default_tasks() if t.kind == "tool_math"][0]
    traj = collect_episode(task, ByteTokenizer(), rng=random.Random(0))
    torch.manual_seed(0)
    model = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=512))
    ids = torch.tensor([traj.input_ids], dtype=torch.long)
    mask = torch.tensor([traj.action_mask], dtype=torch.long)
    logits = model(ids).logits.detach().clone().requires_grad_(True)
    logps = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    token_logps = logps.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    shifted_mask = mask[:, 1:].bool()
    masked_loss = -(token_logps * shifted_mask).sum() / shifted_mask.sum()
    masked_loss.backward()
    grad = logits.grad[:, :-1]  # type: ignore[union-attr]
    assert float(grad[~shifted_mask].abs().max()) == 0.0  # observations: no gradient
    assert float(grad[shifted_mask].abs().sum()) > 0.0  # actions: gradient flows


def test_lookup_two_hop_chaining() -> None:
    task = [t for t in default_tasks() if t.kind == "lookup_json"][0]
    traj = collect_episode(task, ByteTokenizer(), rng=random.Random(0))
    raw = bytes(b for b in traj.input_ids if b < 256)
    assert b"france" in raw and b"Paris" in raw
    assert traj.final_answer == '{"answer": "Paris"}'


def test_multiturn_training_smoke_gspo_and_grpo() -> None:
    fast_tasks = [t for t in default_tasks() if t.kind != "tool_code"]
    tokenizer = ByteTokenizer()
    del tokenizer
    for algorithm in ("gspo", "grpo"):
        torch.manual_seed(0)
        model = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=512))
        result = train_multiturn(
            model,
            tasks=fast_tasks,
            config=MultiturnConfig(algorithm=algorithm, steps=2, seed=0),
        )
        assert len(result.history) == 2
        assert all(torch.isfinite(torch.tensor(list(row.values()))).all() for row in result.history)
        assert result.final_win_rate_pct == 100.0


def test_plot_gspo_multiturn_e2e(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "plot_gspo_multiturn", REPO_ROOT / "scripts" / "plot_gspo_multiturn.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    csv_path = tmp_path / "gspo.csv"
    png_path = tmp_path / "gspo.png"
    assert module.main(["--steps", "2", "--csv", str(csv_path), "--out", str(png_path)]) == 0
    assert png_path.is_file() and png_path.stat().st_size > 0
    import csv

    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["algorithm"] for r in rows} == {"grpo", "gspo"}
    gspo = [r for r in rows if r["algorithm"] == "gspo"][0]
    grpo = [r for r in rows if r["algorithm"] == "grpo"][0]
    assert float(gspo["importance_ratio_std"]) < float(grpo["importance_ratio_std"])

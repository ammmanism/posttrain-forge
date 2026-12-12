"""Entrypoint coverage: module CLIs exercised in-process on tiny inputs."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")


def test_pretrain_main_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    from posttrain_forge.training.pretrain import main

    assert main(["--seq-len", "16"]) == 0
    assert "pretrain:" in capsys.readouterr().out


def test_sft_main_tiny(capsys: pytest.CaptureFixture[str]) -> None:
    from posttrain_forge.training.sft import main

    assert main(["--tiny", "--epochs", "2"]) == 0
    assert "sft:" in capsys.readouterr().out


def test_lora_peft_backend_missing_raises() -> None:
    pytest.importorskip("torch")
    from posttrain_forge.training.lora_qlora import build_peft_model

    if __import__("importlib").util.find_spec("peft") is not None:
        pytest.skip("peft installed; error path not applicable")
    with pytest.raises(ImportError, match="peft"):
        build_peft_model("Qwen/Qwen2.5-1.5B", use_nf4=True)


def test_lora_main_tiny_writes_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from posttrain_forge.training.lora_qlora import main

    out = tmp_path / "ablation.csv"
    assert main(["--tiny", "--steps", "2", "--output", str(out)]) == 0
    assert out.is_file()
    assert "lora_r8" in capsys.readouterr().out


def test_grpo_main_smoke_writes_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from posttrain_forge.rl.grpo import main

    out = tmp_path / "grpo.csv"
    assert main(["--smoke", "--steps", "3", "--output", str(out)]) == 0
    assert out.is_file()
    assert "grpo[dapo]" in capsys.readouterr().out


def test_promote_main_demo_and_rollback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from posttrain_forge.eval.promote import main

    uri = (tmp_path / "mlruns").resolve().as_uri()
    audit = tmp_path / "promotion_gate.csv"
    assert main(["demo", "--tracking-uri", uri, "--audit-csv", str(audit)]) == 0
    assert "APPROVED" in capsys.readouterr().out
    assert main(["rollback", "--tracking-uri", uri, "--audit-csv", str(audit)]) == 0
    assert "rollback:" in capsys.readouterr().out


def test_ope_run_small_dataset(tmp_path: Path) -> None:
    """In-process OPE sweep on a tiny corpus (covers run_ope paths)."""
    from benchmarks.data.build_router_dataset import build_queries, write_csv

    dataset = tmp_path / "small.csv"
    write_csv(build_queries(300, seed=11), dataset)
    from posttrain_forge.router.ope import run_ope

    rows, baselines = run_ope(dataset)
    assert rows and baselines
    policies = {str(r["policy"]) for r in rows}
    assert "posttrain_forge_calibrated_lgbm" in policies
    assert "always_frontier" in policies

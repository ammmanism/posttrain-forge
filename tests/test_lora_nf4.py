"""LoRA merge parity, NF4 quantization bounds, and the <15s CPU smoke run."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from posttrain_forge.training.lora_qlora import (  # noqa: E402
    NF4_LEVELS,
    LoRALinear,
    NF4QuantizedLinear,
    build_tiny_method,
)
from posttrain_forge.training.tiny_lm import count_parameters  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lora_zero_init_matches_base_and_merge_parity() -> None:
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 8, bias=True)
    lora = LoRALinear(base, rank=4, alpha=8)
    x = torch.randn(3, 16)
    with torch.no_grad():
        # B is zero-initialized, so a fresh adapter is exactly the base.
        assert torch.allclose(lora(x), base(x), atol=1e-6)
        lora.lora_B.add_(torch.randn_like(lora.lora_B) * 0.1)
        before = lora(x).clone()
        lora.merge()
        after = lora(x)
        assert float((before - after).abs().max()) < 1e-5
        lora.unmerge()
        restored = lora(x)
        assert float((before - restored).abs().max()) < 1e-5


def test_nf4_table_is_exact_bnb_levels() -> None:
    assert len(NF4_LEVELS) == 16
    assert list(NF4_LEVELS) == sorted(NF4_LEVELS)
    assert NF4_LEVELS[0] == -1.0 and NF4_LEVELS[-1] == 1.0
    assert NF4_LEVELS[1] == -0.6961928009986877
    assert NF4_LEVELS[7] == 0.0


def _block_absmax(weight: torch.Tensor, blocksize: int) -> torch.Tensor:
    blocks = weight.view(weight.shape[0], -1, blocksize)
    return (
        blocks.abs()
        .amax(dim=-1, keepdim=True)
        .expand_as(weight.view(blocks.shape))
        .reshape(weight.shape)
    )


@pytest.mark.parametrize("double_quant", [False, True])
def test_nf4_quantize_dequantize_error_bound(double_quant: bool) -> None:
    torch.manual_seed(0)
    weight = torch.randn(8, 64) * 0.1
    layer = NF4QuantizedLinear.from_weight(weight, blocksize=64, double_quant=double_quant)
    assert layer.codes.dtype == torch.uint8
    assert int(layer.codes.max()) <= 15
    restored = layer.dequantize_weight()
    assert restored.shape == weight.shape
    absmax = _block_absmax(weight, 64)
    max_err = (restored - weight).abs()
    bound = (0.20 if double_quant else 0.16) * absmax
    assert bool((max_err <= bound + 1e-6).all())
    assert float(max_err.mean()) < 0.05 * float(absmax.mean())


def test_ablation_trainable_counts_ordering() -> None:
    counts = {
        method: count_parameters(build_tiny_method(method), trainable_only=True)
        for method in ("full_sft", "lora_r8", "lora_r16", "qlora_nf4_r16")
    }
    assert counts["full_sft"] > counts["lora_r16"] > counts["lora_r8"] > 0
    assert counts["qlora_nf4_r16"] == counts["lora_r16"]


def test_tiny_ablation_and_plot_smoke_under_15s(tmp_path: Path) -> None:
    start = time.perf_counter()
    csv_path = tmp_path / "lora_vs_qlora.csv"
    png_path = tmp_path / "tradeoff.png"
    ablation = subprocess.run(
        [
            sys.executable,
            "-m",
            "posttrain_forge.training.lora_qlora",
            "--tiny",
            "--steps",
            "4",
            "--output",
            str(csv_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert ablation.returncode == 0, ablation.stderr
    assert csv_path.is_file() and csv_path.stat().st_size > 0
    plot = subprocess.run(
        [
            sys.executable,
            "scripts/plot_lora_qlora.py",
            "--csv",
            str(csv_path),
            "--out",
            str(png_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert plot.returncode == 0, plot.stderr
    assert png_path.is_file() and png_path.stat().st_size > 0
    assert time.perf_counter() - start < 15.0

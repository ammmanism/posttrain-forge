"""LoRA vs. 4-bit NF4 QLoRA ablation.

From-scratch ``LoRALinear`` (rank r, scaling alpha/r, zero-init B, Kaiming A,
exact merge/unmerge) and ``NF4QuantizedLinear`` (exact bitsandbytes NF4
16-level table, blockwise absmax, optional double quantization) so CPU CI
verifies the math without CUDA. ``--backend peft`` uses real peft +
bitsandbytes on CUDA. Results export to benchmarks/results/lora_vs_qlora.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import time
from pathlib import Path

import torch
from torch import nn

# Exact NF4 levels from bitsandbytes `get_4bit_type("nf4")` (normalize by max).
NF4_LEVELS: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
CSV_COLUMNS = [
    "method",
    "trainable_params",
    "trainable_pct",
    "peak_memory_mb",
    "tokens_per_sec",
    "final_eval_loss",
    "eval_perplexity",
    "hardware",
    "git_sha",
]


class LoRALinear(nn.Module):
    """Frozen base linear plus a trainable low-rank branch ΔW = (alpha/r) B A."""

    def __init__(
        self,
        base: nn.Module,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        weight = getattr(base, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.ndim == 2:
            out_features, in_features = weight.shape
        elif hasattr(base, "in_features") and hasattr(base, "out_features"):
            # e.g. NF4QuantizedLinear (no dense .weight until dequantized)
            in_features = int(base.in_features)
            out_features = int(base.out_features)
        else:
            raise TypeError("LoRALinear base must expose a 2-D .weight or in/out features")
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / rank
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout)
        self.merged = False

    def delta_weight(self) -> torch.Tensor:
        """(out, in) LoRA update including scaling."""
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        if not self.merged:
            result = result + (self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return result

    def merge(self) -> None:
        """Fold ΔW into the base weight (no-op if already merged)."""
        if self.merged:
            return
        if not isinstance(getattr(self.base, "weight", None), torch.Tensor):
            raise TypeError("merge() requires a dense nn.Linear-like base weight")
        weight = self.base.weight
        with torch.no_grad():
            weight += self.delta_weight().to(weight.dtype)
        self.merged = True

    def unmerge(self) -> None:
        """Remove ΔW from the base weight (no-op if not merged)."""
        if not self.merged:
            return
        weight = self.base.weight
        with torch.no_grad():
            weight -= self.delta_weight().to(weight.dtype)
        self.merged = False


def _nearest_nf4_codes(normalized: torch.Tensor) -> torch.Tensor:
    levels = torch.tensor(NF4_LEVELS, dtype=normalized.dtype, device=normalized.device)
    distances = (normalized.unsqueeze(-1) - levels).abs()
    return distances.argmin(dim=-1).to(torch.uint8)


class NF4QuantizedLinear(nn.Module):
    """4-bit NF4 weight with blockwise absmax scaling (+ optional double quant).

    Weights are stored as uint8 codes into NF4_LEVELS; each block of
    ``blocksize`` weights along the input dim shares one absmax scale. With
    ``double_quant=True`` the absmax scales themselves are stored as uint8
    affine-quantized values (per-tensor min/max).
    """

    def __init__(
        self,
        codes: torch.Tensor,
        absmax: torch.Tensor,
        *,
        blocksize: int = 64,
        double_quant: bool = False,
        absmax_codes: torch.Tensor | None = None,
        absmax_min: float = 0.0,
        absmax_max: float = 1.0,
        bias: torch.Tensor | None = None,
        orig_in_features: int | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("codes", codes.to(torch.uint8))
        self.absmax = absmax
        self.absmax_codes = absmax_codes
        self.absmax_min = float(absmax_min)
        self.absmax_max = float(absmax_max)
        self.blocksize = int(blocksize)
        self.double_quant = bool(double_quant)
        out_features, padded_in = codes.shape
        # codes may be zero-padded to a blocksize multiple; expose the true dim
        self.in_features = int(orig_in_features) if orig_in_features is not None else padded_in
        self.padded_in_features = padded_in
        self.out_features = out_features
        bias_tensor = torch.zeros(out_features) if bias is None else bias.clone()
        self.register_buffer("bias", bias_tensor)

    @classmethod
    def from_weight(
        cls, weight: torch.Tensor, *, blocksize: int = 64, double_quant: bool = False
    ) -> NF4QuantizedLinear:
        """Quantize a 2-D weight tensor blockwise along dim 1."""
        if weight.ndim != 2:
            raise ValueError("weight must be 2-D")
        orig_in = int(weight.shape[1])
        pad_len = (-orig_in) % blocksize  # zero-pad final partial block
        padded = (
            torch.nn.functional.pad(weight.float(), (0, pad_len)) if pad_len else weight.float()
        )
        blocks = padded.view(weight.shape[0], -1, blocksize)
        absmax = blocks.abs().amax(dim=-1).clamp_min(1e-12)
        normalized = blocks / absmax.unsqueeze(-1)
        codes = _nearest_nf4_codes(normalized).view(padded.shape)
        kwargs: dict[str, object] = {}
        stored_absmax = absmax
        if double_quant:
            lo = float(absmax.min().item())
            hi = float(absmax.max().item())
            scale = max(hi - lo, 1e-12)
            absmax_codes = torch.round((absmax - lo) / scale * 255).to(torch.uint8)
            stored_absmax = absmax_codes.float() / 255.0 * scale + lo
            kwargs = {"absmax_codes": absmax_codes, "absmax_min": lo, "absmax_max": hi}
        return cls(
            codes,
            stored_absmax,
            blocksize=blocksize,
            double_quant=double_quant,
            orig_in_features=orig_in,
            **kwargs,  # type: ignore[arg-type]
        )

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, *, blocksize: int = 64, double_quant: bool = True
    ) -> NF4QuantizedLinear:
        layer = cls.from_weight(linear.weight.data, blocksize=blocksize, double_quant=double_quant)
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.data.to(layer.bias.dtype))
        return layer

    def dequantize_weight(self) -> torch.Tensor:
        """Reconstruct the dense (out, in) weight from codes and scales."""
        levels = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=self.codes.device)
        values = levels[self.codes.long().to(levels.device)]
        out_f, padded_in = self.codes.shape
        blocks = values.view(out_f, -1, self.blocksize)
        scales = self.absmax.to(values.device).clamp_min(0)
        dense = (blocks * scales.unsqueeze(-1)).view(out_f, padded_in)
        return dense[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize_weight().to(dtype=x.dtype, device=x.device)
        bias = self.bias.to(dtype=x.dtype, device=x.device)
        return torch.nn.functional.linear(x, weight, bias)


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _replace_linears(module: nn.Module, factory: object) -> None:
    for name, child in list(module.named_children()):
        if name == "lm_head":
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, factory(child))  # type: ignore[operator]
        else:
            _replace_linears(child, factory)


def build_tiny_method(method: str, seed: int = 0) -> nn.Module:
    """Build a TinyCausalLM configured for one ablation method."""
    from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig

    torch.manual_seed(seed)
    model: nn.Module = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=128))
    if method == "full_sft":
        return model
    if method in ("lora_r8", "lora_r16"):
        rank = 8 if method == "lora_r8" else 16
        _replace_linears(model, lambda lin: LoRALinear(lin, rank=rank, alpha=2 * rank))
    elif method == "qlora_nf4_r16":

        def _qlora(lin: nn.Linear) -> LoRALinear:
            return LoRALinear(
                NF4QuantizedLinear.from_linear(lin, double_quant=True), rank=16, alpha=32
            )

        _replace_linears(model, _qlora)
    else:
        raise ValueError(f"unknown method: {method}")
    # PEFT discipline: only adapter parameters train (embeddings/norms frozen).
    for name, param in model.named_parameters():
        param.requires_grad_(name.endswith("lora_A") or name.endswith("lora_B"))
    return model


def _param_bytes(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total / (1024 * 1024)


def run_ablation(
    methods: tuple[str, ...] = ("full_sft", "lora_r8", "lora_r16", "qlora_nf4_r16"),
    *,
    seed: int = 0,
    steps: int = 12,
    seq_len: int = 32,
    batch_size: int = 4,
    device: str = "cpu",
) -> list[dict[str, object]]:
    """Train each method on identical seeded synthetic tokens; return rows."""
    from posttrain_forge.training.pretrain import TrainConfig, evaluate_loss, train_causal_lm
    from posttrain_forge.training.tiny_lm import count_parameters

    gen = torch.Generator().manual_seed(seed)
    train_tokens = torch.randint(0, 261, (steps * batch_size, seq_len), generator=gen)
    eval_tokens = torch.randint(0, 261, (batch_size, seq_len), generator=gen)
    train_batches = [
        (train_tokens[i : i + batch_size], train_tokens[i : i + batch_size])
        for i in range(0, steps * batch_size, batch_size)
    ]
    eval_batches = [(eval_tokens, eval_tokens)]
    hardware = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    rows: list[dict[str, object]] = []
    for method in methods:
        model = build_tiny_method(method, seed=seed).to(device)
        # Denominator counts NF4 code buffers as weight slots so trainable_pct
        # is comparable across methods (NF4 weights are buffers, not Parameters).
        total = count_parameters(model) + sum(
            m.codes.numel() for m in model.modules() if isinstance(m, NF4QuantizedLinear)
        )
        trainable = count_parameters(model, trainable_only=True)
        evaluate_loss(model, eval_batches)  # untimed warmup (first-call overhead)
        start = time.perf_counter()
        result = train_causal_lm(
            model,
            train_batches,
            TrainConfig(epochs=1, lr=3e-3, warmup_steps=2, seed=seed),
        )
        elapsed = max(time.perf_counter() - start, 1e-9)
        final_loss = evaluate_loss(model, eval_batches)
        rows.append(
            {
                "method": method,
                "trainable_params": trainable,
                "trainable_pct": round(100.0 * trainable / max(1, total), 4),
                "peak_memory_mb": round(_param_bytes(model), 4),
                "tokens_per_sec": round(result.tokens_seen / elapsed, 2),
                "final_eval_loss": round(final_loss, 6),
                "eval_perplexity": round(math.exp(min(final_loss, 50.0)), 4),
                "hardware": hardware,
                "git_sha": _git_sha(),
            }
        )
        del model
    return rows


def write_csv(rows: list[dict[str, object]], path: Path) -> Path:
    """Write ablation rows to *path* with CSV_COLUMNS order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in CSV_COLUMNS})
    return path


def build_peft_model(model_name: str, *, use_nf4: bool, rank: int = 16) -> nn.Module:
    """Real PEFT/bnb path (CUDA + [cuda] extra): 4-bit NF4 when *use_nf4*."""
    try:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
    except ImportError as exc:  # pragma: no cover - requires [cuda] extra
        raise ImportError(
            "peft/transformers required for --backend peft; install with: pip install -e '.[cuda]'"
        ) from exc
    kwargs: dict[str, object] = {}
    if use_nf4:  # pragma: no cover - CUDA only
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    base = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=False, **kwargs)
    config = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model: nn.Module = get_peft_model(base, config)
    return model


def main(argv: list[str] | None = None) -> int:
    """Run the LoRA vs QLoRA ablation (--tiny for the CPU smoke path)."""
    parser = argparse.ArgumentParser(description="LoRA vs NF4 QLoRA ablation.")
    parser.add_argument("--tiny", action="store_true", help="Tiny CPU ablation (CI path)")
    parser.add_argument("--backend", choices=["scratch", "peft"], default="scratch")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="benchmarks/results/lora_vs_qlora.csv")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--methods",
        default="full_sft,lora_r8,lora_r16,qlora_nf4_r16",
        help="Comma-separated ablation methods to run (subset allowed)",
    )
    args = parser.parse_args(argv)
    if args.backend == "peft":  # pragma: no cover - CUDA/GPU path
        if not args.model_name:
            parser.error("--backend peft requires --model-name")
        build_peft_model(args.model_name, use_nf4=True)
        print("peft backend: model built (CUDA run not exercised in CPU CI)")
        return 0
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    valid = {"full_sft", "lora_r8", "lora_r16", "qlora_nf4_r16"}
    unknown = set(methods) - valid
    if unknown or not methods:
        parser.error(f"unknown methods {sorted(unknown)}; choose from {sorted(valid)}")
    rows = run_ablation(methods=methods, seed=args.seed, steps=args.steps, device=args.device)
    path = write_csv(rows, Path(args.output))
    for row in rows:
        print(
            f"{row['method']}: trainable={row['trainable_params']} "
            f"({row['trainable_pct']}%) eval_loss={row['final_eval_loss']:.4f} "
            f"ppl={row['eval_perplexity']:.2f} tok/s={row['tokens_per_sec']:.1f}"
        )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

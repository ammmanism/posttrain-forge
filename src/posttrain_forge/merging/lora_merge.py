"""Multi-specialist LoRA merging: soup, TIES, DARE-TIES, heterogeneous SVD.

All operators work in full delta space ΔW_k = (alpha_k / r_k) B_k A_k and are
audited: every merge returns exact tensors plus a reconstruction report where
applicable. TIES = trim bottom magnitudes → elect dominant sign → disjoint
mean. DARE = random-drop + rescale by 1/(1-p) before TIES. Heterogeneous-rank
merging merges deltas of *different* ranks and re-factorizes via truncated
SVD to a target rank with exact Frobenius reconstruction-error logging.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


def delta_weight(a: torch.Tensor, b: torch.Tensor, alpha: float) -> torch.Tensor:
    """ΔW = (alpha / r) B A with r = A.shape[0]."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError(f"incompatible LoRA shapes A{a.shape} B{b.shape}")
    rank = a.shape[0]
    return (b @ a) * (float(alpha) / rank)


@dataclass(frozen=True)
class LoRAAdapter:
    """One specialist adapter (A, B, alpha) with its delta-weight view."""

    a: torch.Tensor
    b: torch.Tensor
    alpha: float

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    def delta(self) -> torch.Tensor:
        return delta_weight(self.a, self.b, self.alpha)


def _check_deltas(deltas: Sequence[torch.Tensor]) -> None:
    if not deltas:
        raise ValueError("at least one delta tensor is required")
    shape = deltas[0].shape
    for delta in deltas:
        if delta.shape != shape:
            raise ValueError(f"delta shape mismatch: {delta.shape} vs {shape}")


def linear_soup(
    deltas: Sequence[torch.Tensor], weights: Sequence[float] | None = None
) -> torch.Tensor:
    """Weighted mean of delta weights (task arithmetic / LoRA soup)."""
    _check_deltas(deltas)
    if weights is None:
        stacked = torch.stack([d.float() for d in deltas])
        return stacked.mean(dim=0)
    if len(weights) != len(deltas):
        raise ValueError("weights must match number of deltas")
    total = float(sum(weights))
    if total == 0:
        raise ValueError("weights must not sum to zero")
    result = torch.zeros_like(deltas[0], dtype=torch.float32)
    for weight, delta in zip(weights, deltas, strict=True):
        result = result + (float(weight) / total) * delta.float()
    return result


def trim_magnitudes(delta: torch.Tensor, keep_fraction: float) -> torch.Tensor:
    """Zero the bottom (1-keep_fraction) fraction of entries by magnitude."""
    if not 0.0 < keep_fraction <= 1.0:
        raise ValueError("keep_fraction must be in (0, 1]")
    if keep_fraction >= 1.0:
        return delta.clone()
    flat_abs = delta.float().abs().reshape(-1)
    k = max(1, int(round(keep_fraction * flat_abs.numel())))
    threshold = torch.topk(flat_abs, k).values[-1]
    return torch.where(
        delta.float().abs() >= threshold,
        delta.float(),
        torch.zeros_like(delta, dtype=torch.float32),
    )


def elect_sign(deltas: Sequence[torch.Tensor]) -> torch.Tensor:
    """Per-element dominant sign: sign of the sum of (trimmed) deltas."""
    _check_deltas(deltas)
    total = torch.stack([d.float() for d in deltas]).sum(dim=0)
    return torch.sign(total)


def ties_merge(deltas: Sequence[torch.Tensor], *, trim_rate: float = 0.8) -> torch.Tensor:
    """TIES: trim bottom-`trim_rate` magnitudes, elect signs, disjoint mean."""
    _check_deltas(deltas)
    if not 0.0 <= trim_rate < 1.0:
        raise ValueError("trim_rate must be in [0, 1)")
    keep_fraction = 1.0 - trim_rate
    trimmed = [trim_magnitudes(d, keep_fraction) for d in deltas]
    signs = elect_sign(trimmed)
    stacked = torch.stack(trimmed)
    agree = (torch.sign(stacked) == signs.unsqueeze(0)).float()
    summed = (stacked * agree).sum(dim=0)
    counts = agree.sum(dim=0).clamp_min(1.0)
    return summed / counts


def dare_merge(
    deltas: Sequence[torch.Tensor],
    *,
    drop_rate: float = 0.5,
    seed: int = 0,
) -> list[torch.Tensor]:
    """DARE pre-step: random-drop entries at rate p, rescale survivors by 1/(1-p)."""
    _check_deltas(deltas)
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate must be in [0, 1)")
    if drop_rate == 0.0:
        return [d.float().clone() for d in deltas]
    generator = torch.Generator().manual_seed(seed)
    dropped: list[torch.Tensor] = []
    for delta in deltas:
        keep_mask = torch.rand(delta.shape, generator=generator, device="cpu") >= drop_rate
        scaled = delta.float().to("cpu") * keep_mask.float() / (1.0 - drop_rate)
        dropped.append(scaled.to(delta.device))
    return dropped


def dare_ties_merge(
    deltas: Sequence[torch.Tensor],
    *,
    drop_rate: float = 0.5,
    trim_rate: float = 0.8,
    seed: int = 0,
) -> torch.Tensor:
    """DARE (drop+rescale) followed by TIES sign-election merge."""
    dropped = dare_merge(deltas, drop_rate=drop_rate, seed=seed)
    return ties_merge(dropped, trim_rate=trim_rate)


@dataclass(frozen=True)
class HeterogeneousMergeResult:
    """Merged adapter re-projected to target rank, with exact error audit."""

    a_out: torch.Tensor
    b_out: torch.Tensor
    alpha_out: float
    merged_delta: torch.Tensor
    reconstruction_error_frobenius: float
    relative_reconstruction_error: float

    @property
    def reconstructed_delta(self) -> torch.Tensor:
        return delta_weight(self.a_out, self.b_out, self.alpha_out)

    @property
    def rank(self) -> int:
        return int(self.a_out.shape[0])


def merge_heterogeneous(
    adapters: Sequence[LoRAAdapter],
    *,
    target_rank: int,
    method: str = "linear",
    weights: Sequence[float] | None = None,
    trim_rate: float = 0.8,
    drop_rate: float = 0.5,
    seed: int = 0,
) -> HeterogeneousMergeResult:
    """Merge differently-ranked adapters; SVD-truncate the merged delta to r_out.

    Factorization uses the balanced split A = diag(sqrt(S_r)) V_r,
    B = U_r diag(sqrt(S_r)) with alpha_out = target_rank, so
    (alpha_out / r_out) * B A is exactly the rank-r_out truncation.
    """
    if not adapters:
        raise ValueError("at least one adapter is required")
    if target_rank <= 0:
        raise ValueError("target_rank must be positive")
    deltas = [adapter.delta() for adapter in adapters]
    _check_deltas(deltas)
    if method == "linear":
        merged = linear_soup(deltas, weights)
    elif method == "ties":
        merged = ties_merge(deltas, trim_rate=trim_rate)
    elif method == "dare_ties":
        merged = dare_ties_merge(deltas, drop_rate=drop_rate, trim_rate=trim_rate, seed=seed)
    else:
        raise ValueError(f"unknown merge method: {method}")
    u, s, vh = torch.linalg.svd(merged.float(), full_matrices=False)
    r = min(target_rank, s.numel())
    sqrt_s = torch.sqrt(s[:r])
    b_out = u[:, :r] * sqrt_s.unsqueeze(0)
    a_out = sqrt_s.unsqueeze(1) * vh[:r, :]
    # Pad back to target_rank with zero rows/cols if the delta is low-rank.
    if r < target_rank:
        pad = target_rank - r
        a_out = torch.cat([a_out, torch.zeros(pad, a_out.shape[1], dtype=a_out.dtype)], dim=0)
        b_out = torch.cat([b_out, torch.zeros(b_out.shape[0], pad, dtype=b_out.dtype)], dim=1)
    reconstructed = delta_weight(a_out, b_out, float(target_rank))
    error = float(torch.linalg.norm(merged.float() - reconstructed).item())
    denom = float(torch.linalg.norm(merged.float()).item())
    return HeterogeneousMergeResult(
        a_out=a_out,
        b_out=b_out,
        alpha_out=float(target_rank),
        merged_delta=merged,
        reconstruction_error_frobenius=error,
        relative_reconstruction_error=error / denom if denom > 0 else 0.0,
    )


__all__ = [
    "HeterogeneousMergeResult",
    "LoRAAdapter",
    "dare_merge",
    "dare_ties_merge",
    "delta_weight",
    "elect_sign",
    "linear_soup",
    "merge_heterogeneous",
    "ties_merge",
    "trim_magnitudes",
]

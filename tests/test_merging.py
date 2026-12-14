"""TIES/DARE analytical fixtures and heterogeneous-rank SVD merge audits."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from posttrain_forge.merging.lora_merge import (  # noqa: E402
    LoRAAdapter,
    dare_merge,
    dare_ties_merge,
    delta_weight,
    elect_sign,
    linear_soup,
    merge_heterogeneous,
    ties_merge,
    trim_magnitudes,
)


def test_linear_soup_weighted_exact() -> None:
    d1 = torch.tensor([[1.0, 2.0]])
    d2 = torch.tensor([[3.0, 4.0]])
    assert torch.allclose(linear_soup([d1, d2]), torch.tensor([[2.0, 3.0]]))
    assert torch.allclose(linear_soup([d1, d2], weights=[3.0, 1.0]), torch.tensor([[1.5, 2.5]]))


def test_trim_magnitudes_exact() -> None:
    delta = torch.tensor([[0.1, -5.0], [2.0, -0.5]])
    trimmed = trim_magnitudes(delta, keep_fraction=0.5)
    assert torch.equal(trimmed, torch.tensor([[0.0, -5.0], [2.0, 0.0]]))


def test_ties_sign_election_and_disjoint_mean() -> None:
    d1 = torch.tensor([[2.0, -1.0], [0.1, 5.0]])
    d2 = torch.tensor([[1.0, 3.0], [-0.2, -4.0]])
    trimmed1 = trim_magnitudes(d1, 0.5)
    trimmed2 = trim_magnitudes(d2, 0.5)
    assert elect_sign([trimmed1, trimmed2]).tolist() == [[1.0, 1.0], [0.0, 1.0]]
    merged = ties_merge([d1, d2], trim_rate=0.5)
    # (0,0): only d1's +2 agrees -> 2 ; (0,1): only d2's +3 -> 3
    # (1,0): trimmed away by both -> 0 ; (1,1): elected + (sum 5-4>0): d1's 5 -> 5
    assert torch.equal(merged, torch.tensor([[2.0, 3.0], [0.0, 5.0]]))


def test_dare_rescale_invariant() -> None:
    delta = torch.arange(1.0, 17.0).reshape(4, 4)
    dropped = dare_merge([delta], drop_rate=0.5, seed=0)[0]
    survivors = dropped[dropped != 0]
    assert survivors.numel() > 0
    # Every survivor is exactly rescaled by 1/(1-p) = 2 (single-delta case).
    for value in survivors.tolist():
        assert value / 2.0 in delta.reshape(-1).tolist()
    # DARE-TIES on a single delta (no sign conflicts) preserves kept/rescaled.
    merged = dare_ties_merge([delta], drop_rate=0.5, trim_rate=0.0, seed=0)
    kept = merged[merged != 0]
    assert torch.allclose(kept / 2.0, dropped[dropped != 0] / 2.0)


def _adapter(rank: int, seed: int, out: int = 12, inn: int = 8) -> LoRAAdapter:
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(rank, inn, generator=generator) * 0.3
    b = torch.randn(out, rank, generator=generator) * 0.3
    return LoRAAdapter(a=a, b=b, alpha=float(2 * rank))


def test_heterogeneous_merge_shapes_and_error() -> None:
    adapters = [_adapter(4, 1), _adapter(8, 2)]
    result = merge_heterogeneous(adapters, target_rank=8, method="linear")
    assert result.a_out.shape == (8, 8)
    assert result.b_out.shape == (12, 8)
    assert result.rank == 8
    # Reconstruction error equals the discarded singular tail (computed exactly).
    merged = result.merged_delta
    s = torch.linalg.svdvals(merged.float())
    tail = float(torch.sqrt((s[8:] ** 2).sum()))
    assert result.reconstruction_error_frobenius == pytest.approx(tail, rel=1e-4, abs=1e-5)
    assert 0.0 <= result.relative_reconstruction_error < 1.0
    # Reconstructed delta is exactly the rank-8 truncation.
    recon = result.reconstructed_delta
    assert torch.allclose(recon, (result.b_out @ result.a_out) * (result.alpha_out / 8))


def test_heterogeneous_merge_exact_low_rank() -> None:
    adapters = [_adapter(2, 3), _adapter(2, 4)]
    result = merge_heterogeneous(adapters, target_rank=4, method="linear")
    # Sum of two rank-2 deltas has rank <= 4: truncation to 4 is exact.
    assert result.reconstruction_error_frobenius < 1e-5


def test_merge_methods_agree_on_single_adapter() -> None:
    adapter = _adapter(4, 5)
    delta = adapter.delta()
    # delta_weight helper matches the adapter's own delta.
    assert torch.allclose(delta_weight(adapter.a, adapter.b, adapter.alpha), delta)
    # Linear merge of one adapter is exact at its own rank.
    result = merge_heterogeneous([adapter], target_rank=4, method="linear")
    assert result.reconstruction_error_frobenius < 1e-5
    # TIES on one adapter first trims 80% of magnitudes, then factorizes.
    tied = merge_heterogeneous([adapter], target_rank=4, method="ties")
    assert torch.allclose(tied.merged_delta, trim_magnitudes(delta, 0.2))

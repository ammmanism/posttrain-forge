"""Verifier headroom-correlation diagnostics: Spearman, Kendall, capture ratio.

Empirical production rule: when verifier correlation is high (verifiable
math/code scoring), Best-of-N scales cleanly with compute; when correlation
is low (~0.1-0.2, open-ended tasks), BoN plateaus and candidate fusion or
single-pass RLVR post-training wins on accuracy-per-dollar.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks with ties averaged (matches scipy.stats.rankdata)."""
    order = np.argsort(values, kind="mergesort")
    ranks: np.ndarray = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank for ties[i..j]
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (Pearson on average ranks)."""
    x_arr: np.ndarray = np.asarray(x, dtype=np.float64).ravel()
    y_arr: np.ndarray = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.shape != y_arr.shape or x_arr.size < 2:
        raise ValueError("x and y must be equally long with >= 2 points")
    rx = _average_ranks(x_arr)
    ry = _average_ranks(y_arr)
    rx_c: np.ndarray = rx - rx.mean()
    ry_c: np.ndarray = ry - ry.mean()
    denom = float(np.sqrt((rx_c**2).sum() * (ry_c**2).sum()))
    if denom == 0.0:
        return 0.0
    return float((rx_c * ry_c).sum() / denom)


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall tau-b with tie correction (matches scipy.stats.kendalltau)."""
    x_arr: np.ndarray = np.asarray(x, dtype=np.float64).ravel()
    y_arr: np.ndarray = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.shape != y_arr.shape or x_arr.size < 2:
        raise ValueError("x and y must be equally long with >= 2 points")
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    n = x_arr.size
    for i in range(n):
        for j in range(i + 1, n):
            dx = np.sign(x_arr[i] - x_arr[j])
            dy = np.sign(y_arr[i] - y_arr[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx == dy:
                concordant += 1
            else:
                discordant += 1
    denom = np.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom == 0:
        return 0.0
    return float((concordant - discordant) / denom)


def headroom_capture_ratio(method_score: float, pass1_score: float, oracle_score: float) -> float:
    """(method - Pass@1) / (Oracle - Pass@1); 0.0 when no headroom exists."""
    denominator = oracle_score - pass1_score
    if denominator == 0:
        return 0.0
    return float((method_score - pass1_score) / denominator)


def correlation_report(scores: Sequence[float], qualities: Sequence[float]) -> dict[str, float]:
    """Spearman + Kendall between verifier scores and ground-truth quality."""
    return {
        "spearman_rho": spearman_rho(scores, qualities),
        "kendall_tau": kendall_tau(scores, qualities),
        "n": float(len(scores)),
    }


def recommend_strategy(spearman_rho_value: float) -> str:
    """Production decision rule from verifier correlation strength."""
    if spearman_rho_value >= 0.70:
        return "verifiable: best-of-N scales cleanly with compute"
    if spearman_rho_value >= 0.35:
        return "moderate correlation: BoN with caution; compare fusion at matched cost"
    return "low correlation (~0.1-0.2): prefer candidate fusion or single-pass RLVR post-training"


def capture_table(results: Mapping[str, float], pass1: float, oracle: float) -> dict[str, float]:
    """Headroom capture ratio per method given shared Pass@1/Oracle anchors."""
    return {
        method: headroom_capture_ratio(score, pass1, oracle) for method, score in results.items()
    }


__all__ = [
    "capture_table",
    "correlation_report",
    "headroom_capture_ratio",
    "kendall_tau",
    "recommend_strategy",
    "spearman_rho",
]

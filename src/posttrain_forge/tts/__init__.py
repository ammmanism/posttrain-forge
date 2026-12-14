"""Test-time compute scaling: strategies + verifier headroom diagnostics."""

from posttrain_forge.tts.diagnostics import (
    correlation_report,
    headroom_capture_ratio,
    kendall_tau,
    recommend_strategy,
    spearman_rho,
)
from posttrain_forge.tts.strategies import (
    Candidate,
    best_of_n,
    canonical_answer,
    evaluate_strategies,
    fuse_candidates,
    majority_vote,
    oracle_select,
)

__all__ = [
    "Candidate",
    "best_of_n",
    "canonical_answer",
    "correlation_report",
    "evaluate_strategies",
    "fuse_candidates",
    "headroom_capture_ratio",
    "kendall_tau",
    "majority_vote",
    "oracle_select",
    "recommend_strategy",
    "spearman_rho",
]

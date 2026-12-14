"""Compute-budget vs post-training economics benchmark (seeded simulation).

Candidate pools are simulated from per-prompt success probabilities (nested
pools of 16, truncated per budget N) so the scaling laws of each strategy —
not any one model's quirks — are measured. Verifiable scoring is exact;
the noisy RM scorer adds seeded Gaussian noise to true quality (the standard
simulation of a learned reward model); fusion ranks with the noisy RM.
A single-pass RLVR-post-trained model (success probabilities shifted up by a
fixed delta) is the N=1 comparison point. This is a simulation study: numbers
describe strategy geometry, not a deployed model's measured accuracy.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from posttrain_forge.rl.rewards import score_math_response
from posttrain_forge.tts.diagnostics import headroom_capture_ratio, recommend_strategy, spearman_rho
from posttrain_forge.tts.strategies import Candidate, canonical_answer, evaluate_strategies

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "test_time_scaling.csv"
CSV_COLUMNS = [
    "method",
    "budget_n",
    "accuracy_pct",
    "cost_per_1000_usd",
    "pass_at_1_pct",
    "oracle_pct",
    "headroom_capture_ratio",
    "spearman_rho",
]
COST_PER_CANDIDATE_USD = 0.40  # per 1,000 candidates generated
FUSION_SYNTHESIS_COST_USD = 0.20  # per 1,000 queries, flat synthesis call
BUDGETS = (1, 2, 4, 8, 16)


def _build_pools(
    n_prompts: int = 240, pool_size: int = 16, seed: int = 42
) -> tuple[list[list[Candidate]], list[str], list[float]]:
    """Nested candidate pools + golds + per-prompt base success probs."""
    rng = random.Random(seed)
    pools: list[list[Candidate]] = []
    golds: list[str] = []
    probs: list[float] = []
    for i in range(n_prompts):
        gold = str(1000 + i)
        golds.append(gold)
        p_correct = rng.betavariate(2.0, 2.0)
        probs.append(p_correct)
        pool: list[Candidate] = []
        for _ in range(pool_size):
            correct = rng.random() < p_correct
            if correct:
                pool.append(Candidate(text=f"\\boxed{{{gold}}}", correct=True))
            else:
                offset = 3 if rng.random() < 0.55 else rng.choice([1, 2, 5, 7, 11])
                pool.append(Candidate(text=f"\\boxed{{{int(gold) + offset}}}", correct=False))
        pools.append(pool)
    return pools, golds, probs


def _verifiable_scorer_factory(golds: list[str]):
    def scorer(prompt: str, candidate: str) -> float:
        idx = int(prompt.removeprefix("prompt-"))
        return score_math_response(candidate, golds[idx]).reward

    return scorer


def _noisy_scorer_factory(golds: list[str], seed: int, noise_std: float = 2.0):
    rng = random.Random(seed)

    def scorer(prompt: str, candidate: str) -> float:
        idx = int(prompt.removeprefix("prompt-"))
        quality = 1.0 if canonical_answer(candidate) == canonical_answer(golds[idx]) else 0.0
        return quality + rng.gauss(0.0, noise_std)

    return scorer


def _correlation(scorer, pools: list[list[Candidate]]) -> float:
    scores: list[float] = []
    qualities: list[float] = []
    for idx, pool in enumerate(pools):
        for candidate in pool:
            scores.append(scorer(f"prompt-{idx}", candidate.text))
            qualities.append(1.0 if candidate.correct else 0.0)
    return spearman_rho(scores, qualities)


def build_rows(seed: int = 42) -> list[dict[str, object]]:
    pools, golds, probs = _build_pools(seed=seed)
    verifiable = _verifiable_scorer_factory(golds)
    rho_verifiable = _correlation(verifiable, pools)
    rho_noisy = _correlation(_noisy_scorer_factory(golds, seed=777), pools)
    pass1 = 100.0 * sum(1 for pool in pools if pool[0].correct) / len(pools)

    # Single-pass RLVR model: success probs shifted up, one sample per prompt.
    rlvr_rng = random.Random(seed + 7)
    rlvr_correct = sum(1 for p in probs if rlvr_rng.random() < min(0.97, p + 0.22))
    rlvr_accuracy = 100.0 * rlvr_correct / len(pools)

    rows: list[dict[str, object]] = []
    for budget in BUDGETS:
        truncated = [pool[:budget] for pool in pools]
        with_verifiable = evaluate_strategies(truncated, golds, verifiable)
        with_noisy = evaluate_strategies(
            truncated, golds, _noisy_scorer_factory(golds, seed=1000 + budget)
        )
        oracle = with_verifiable["oracle"]
        method_scores: dict[str, tuple[float, float, float]] = {
            # method -> (accuracy, spearman_rho, extra_cost)
            "oracle_upper_bound": (oracle, rho_verifiable, 0.0),
            "majority_vote": (with_noisy["majority_vote"], rho_noisy, 0.0),
            "bon_noisy_rm": (with_noisy["best_of_n"], rho_noisy, 0.0),
            "bon_verifiable": (with_verifiable["best_of_n"], rho_verifiable, 0.0),
            "fusion": (with_noisy["fusion"], rho_noisy, FUSION_SYNTHESIS_COST_USD),
        }
        for method, (accuracy, rho, extra_cost) in method_scores.items():
            rows.append(
                {
                    "method": method,
                    "budget_n": budget,
                    "accuracy_pct": round(accuracy, 4),
                    "cost_per_1000_usd": round(budget * COST_PER_CANDIDATE_USD + extra_cost, 4),
                    "pass_at_1_pct": round(pass1, 4),
                    "oracle_pct": round(oracle, 4),
                    "headroom_capture_ratio": round(
                        headroom_capture_ratio(accuracy, pass1, oracle), 6
                    ),
                    "spearman_rho": round(rho, 6),
                }
            )
    rows.append(
        {
            "method": "rlvr_single_pass",
            "budget_n": 1,
            "accuracy_pct": round(rlvr_accuracy, 4),
            "cost_per_1000_usd": COST_PER_CANDIDATE_USD,
            "pass_at_1_pct": round(pass1, 4),
            "oracle_pct": round(pass1, 4),
            "headroom_capture_ratio": round(headroom_capture_ratio(rlvr_accuracy, pass1, pass1), 6),
            "spearman_rho": round(rho_noisy, 6),
        }
    )
    print(f"decision rule (noisy rho={rho_noisy:.3f}): {recommend_strategy(rho_noisy)}")
    print(
        f"decision rule (verifiable rho={rho_verifiable:.3f}): {recommend_strategy(rho_verifiable)}"
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_CSV))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    rows = build_rows(seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["budget_n"] in (1, 16):
            print(row)
    print(f"wrote {out_path} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

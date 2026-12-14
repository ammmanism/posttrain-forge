"""TTS invariants, correlation exactness vs scipy, headroom bounds, bench e2e."""

from __future__ import annotations

import csv
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kendalltau, spearmanr

from posttrain_forge.rl.rewards import score_math_response
from posttrain_forge.tts.diagnostics import (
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
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pools(n_prompts: int = 40, pool_size: int = 16, seed: int = 42):
    rng = random.Random(seed)
    pools: list[list[Candidate]] = []
    golds: list[str] = []
    for i in range(n_prompts):
        gold = str(1000 + i)
        golds.append(gold)
        p_correct = rng.betavariate(2.0, 2.0)
        pool = []
        for _ in range(pool_size):
            if rng.random() < p_correct:
                pool.append(Candidate(text=f"\\boxed{{{gold}}}", correct=True))
            else:
                offset = 3 if rng.random() < 0.55 else rng.choice([1, 2, 5, 7])
                pool.append(Candidate(text=f"\\boxed{{{int(gold) + offset}}}", correct=False))
        pools.append(pool)
    return pools, golds


def _verifiable_scorer(golds: list[str]):
    def scorer(prompt: str, candidate: str) -> float:
        idx = int(prompt.removeprefix("prompt-"))
        return score_math_response(candidate, golds[idx]).reward

    return scorer


def test_oracle_dominates_all_strategies_at_every_budget() -> None:
    pools, golds = _pools()
    scorer = _verifiable_scorer(golds)
    for budget in (1, 2, 4, 8, 16):
        results = evaluate_strategies([p[:budget] for p in pools], golds, scorer)
        for method in ("best_of_n", "majority_vote", "fusion"):
            assert results["oracle"] >= results[method], (budget, method)


def test_pass_at_1_equals_bon_and_majority_at_n1() -> None:
    pools, golds = _pools()
    scorer = _verifiable_scorer(golds)
    results = evaluate_strategies([[p[0]] for p in pools], golds, scorer)
    assert results["oracle"] == results["best_of_n"] == results["majority_vote"]


def test_canonical_clustering_math_and_json() -> None:
    assert canonical_answer(r"\boxed{0.5}") == canonical_answer(r"\boxed{1/2}") == "1/2"
    assert canonical_answer('{"b": 1, "a": 2}') == canonical_answer('{"a": 2, "b": 1}')
    candidates = [
        Candidate(text=r"\boxed{0.5}", correct=True),
        Candidate(text=r"\boxed{1/2}", correct=True),
        Candidate(text=r"\boxed{3}", correct=False),
    ]
    assert majority_vote(candidates).correct


def test_fusion_numeric_median_synthesizes() -> None:
    candidates = [
        Candidate(text=r"\boxed{8}", correct=False),
        Candidate(text=r"\boxed{10}", correct=True),
        Candidate(text=r"\boxed{12}", correct=False),
    ]
    scores = {r"\boxed{8}": 0.9, r"\boxed{10}": 0.7, r"\boxed{12}": 0.8}
    fused = fuse_candidates(candidates, "prompt-0", lambda p, c: scores[c], top_m=3)
    assert canonical_answer(fused) == "10"


def test_best_of_n_picks_scorer_argmax() -> None:
    candidates = [Candidate(text="a"), Candidate(text="b"), Candidate(text="c")]
    scores = {"a": 1.0, "b": 5.0, "c": 3.0}
    assert best_of_n(candidates, "p", lambda prompt, c: scores[c]).text == "b"


def test_correlations_match_scipy() -> None:
    rng = np.random.default_rng(0)
    x = np.round(rng.normal(0, 1, 60), 1)  # ties included
    y = np.round(0.7 * x + rng.normal(0, 0.6, 60), 1)
    assert spearman_rho(x, y) == pytest.approx(float(spearmanr(x, y).statistic), abs=1e-9)
    assert kendall_tau(x, y) == pytest.approx(float(kendalltau(x, y).statistic), abs=1e-9)


def test_correlation_extremes() -> None:
    assert spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert kendall_tau([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_headroom_capture_bounds_on_monotonic_inputs() -> None:
    assert headroom_capture_ratio(50.0, 40.0, 90.0) == pytest.approx(0.2)
    assert headroom_capture_ratio(90.0, 40.0, 90.0) == pytest.approx(1.0)
    assert headroom_capture_ratio(40.0, 40.0, 90.0) == pytest.approx(0.0)
    assert headroom_capture_ratio(50.0, 50.0, 50.0) == 0.0  # no headroom guard
    for method_score in (40.0, 55.0, 70.0, 90.0):
        ratio = headroom_capture_ratio(method_score, 40.0, 90.0)
        assert 0.0 <= ratio <= 1.0


def test_recommend_strategy_decision_rule() -> None:
    assert "best-of-N scales" in recommend_strategy(0.95)
    assert "fusion" in recommend_strategy(0.15)
    assert "caution" in recommend_strategy(0.5)


def test_bench_and_plot_e2e(tmp_path: Path) -> None:
    csv_path = tmp_path / "tts.csv"
    png_path = tmp_path / "tts.png"
    bench = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "bench_tts_scaling.py"),
            "--out",
            str(csv_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert bench.returncode == 0, bench.stderr
    plot = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "plot_tts.py"),
            "--csv",
            str(csv_path),
            "--out",
            str(png_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert plot.returncode == 0, plot.stderr
    assert png_path.is_file() and png_path.stat().st_size > 0
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["method"] for r in rows} == {
        "oracle_upper_bound",
        "majority_vote",
        "bon_noisy_rm",
        "bon_verifiable",
        "fusion",
        "rlvr_single_pass",
    }
    oracle16 = [r for r in rows if r["method"] == "oracle_upper_bound" and r["budget_n"] == "16"][0]
    assert float(oracle16["headroom_capture_ratio"]) == 1.0
    verifiable_rho = float(oracle16["spearman_rho"])
    assert verifiable_rho == pytest.approx(1.0)

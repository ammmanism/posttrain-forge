"""SHAP explainability and Offline Policy Evaluation for the router."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from posttrain_forge.router.features import FEATURE_NAMES, PromptFeatureExtractor
from posttrain_forge.router.train_router import (
    REPO_ROOT,
    _build_model,
    _load_dataset,
    cross_validate_family,
)

OPE_CSV_COLUMNS = [
    "tau",
    "policy",
    "cost_per_1000_usd",
    "combined_accuracy_pct",
    "escalation_rate",
]
POLICY_BASELINES = ("always_frontier", "always_small", "length_heuristic")


@dataclass
class RouterExplainer:
    """Fitted router with SHAP top-3 explanation for a single prompt."""

    pipeline: Pipeline
    feature_names: Sequence[str]

    def explain_single(self, prompt: str) -> list[tuple[str, float]]:
        """Top-3 (feature, shap_value) drivers for one prompt.

        Positive SHAP values push toward escalation (small model likely to
        fail); negative push toward local serving. Values are finite.
        """
        try:
            import shap
        except ImportError as exc:  # pragma: no cover - requires [dev] deps
            raise ImportError("shap required: pip install shap") from exc
        features = self.pipeline.named_steps["features"].transform([prompt])
        model = self.pipeline.named_steps["model"]
        if hasattr(model, "get_booster"):  # XGBoost path
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(features)
        else:
            explainer = shap.TreeExplainer(model)
            values = np.asarray(explainer.shap_values(features))
            if isinstance(values, list):
                values = values[-1]
            elif values.ndim == 3:
                values = values[0, :, -1] if values.shape[-1] > 1 else values[0, :, 0]
        flat = np.asarray(values, dtype=np.float64).ravel()
        order = np.argsort(np.abs(flat))[::-1][:3]
        return [(self.feature_names[i], float(flat[i])) for i in order]


def fit_final_router(
    texts: list[str], y: np.ndarray, family: str, seed: int = 7
) -> RouterExplainer:
    """Fit extractor + model on ALL data (final deployed router)."""
    extractor = PromptFeatureExtractor(svd_seed=seed)
    features = extractor.fit_transform(texts)
    model: Any = _build_model(family, seed)
    model.fit(features, y)
    return RouterExplainer(
        pipeline=Pipeline([("features", extractor), ("model", model)]),
        feature_names=list(FEATURE_NAMES),
    )


def length_heuristic_probs(texts: list[str], threshold_tokens: int = 55) -> np.ndarray:
    """Hand-crafted baseline: escalate long prompts."""
    return np.array(
        [1.0 if len(text.split()) > threshold_tokens else 0.0 for text in texts],
        dtype=np.float64,
    )


def policy_cost_accuracy(
    escalation_probs: np.ndarray,
    tau: float,
    small_correct: np.ndarray,
    frontier_correct: np.ndarray,
    small_cost: np.ndarray,
    frontier_cost: np.ndarray,
) -> dict[str, float]:
    """Cost per 1,000 queries and combined accuracy for one threshold."""
    escalate = escalation_probs >= tau
    correct = np.where(escalate, frontier_correct, small_correct).astype(float)
    cost = np.where(escalate, frontier_cost, small_cost).astype(float)
    return {
        "tau": round(tau, 2),
        "cost_per_1000_usd": round(float(cost.mean() * 1000.0), 4),
        "combined_accuracy_pct": round(float(correct.mean() * 100.0), 4),
        "escalation_rate": round(float(escalate.mean()), 4),
    }


def run_ope(
    dataset: Path | None = None,
    *,
    family: str = "lightgbm",
    seed: int = 7,
    out_csv: Path | None = None,
) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
    """OPE sweep over tau for the calibrated router + 3 baselines."""
    dataset = dataset or REPO_ROOT / "benchmarks" / "data" / "router_queries.csv"
    texts, y, small_correct, costs = _load_dataset(dataset)
    frontier_correct = np.array([c["frontier_correct"] for c in costs])
    small_cost = np.array([c["small_cost_usd"] for c in costs])
    frontier_cost = np.array([c["frontier_cost_usd"] for c in costs])
    prediction = cross_validate_family(texts, y, family, seed=seed)
    router_probs = prediction.oof_probs
    policies: dict[str, np.ndarray] = {
        "always_frontier": np.ones(len(texts)),
        "always_small": np.zeros(len(texts)),
        "length_heuristic": length_heuristic_probs(texts),
        "posttrain_forge_calibrated_lgbm": router_probs,
    }
    taus = [round(t, 2) for t in np.arange(0.10, 0.96, 0.05)]
    rows: list[dict[str, float | str]] = []
    baseline_rows: list[dict[str, float | str]] = []
    for name, probs in policies.items():
        for tau in taus:
            scored = policy_cost_accuracy(
                probs, tau, small_correct, frontier_correct, small_cost, frontier_cost
            )
            row: dict[str, float | str] = {
                "tau": scored["tau"],
                "cost_per_1000_usd": scored["cost_per_1000_usd"],
                "combined_accuracy_pct": scored["combined_accuracy_pct"],
                "escalation_rate": scored["escalation_rate"],
                "policy": name,
            }
            if name in POLICY_BASELINES:
                # Threshold-invariant baselines recorded once.
                if tau != taus[0]:
                    continue
                baseline_rows.append(row)
            rows.append(row)
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=OPE_CSV_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: row.get(col, "") for col in OPE_CSV_COLUMNS})
    return rows, baseline_rows


def fit_best_router_for_plot(
    dataset: Path, family: str = "lightgbm", seed: int = 7
) -> tuple[RouterExplainer, list[str], np.ndarray]:
    """Fit on a stratified 80% train split; return (explainer, test texts, test y)."""
    texts, y, _, _ = _load_dataset(dataset)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(skf.split(texts, y))
    train_texts = [texts[i] for i in train_idx]
    test_texts = [texts[i] for i in test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    extractor = PromptFeatureExtractor(svd_seed=seed)
    x_train = extractor.fit_transform(train_texts)  # train split only
    model: Any = _build_model(family, seed)
    model.fit(x_train, y_train)
    explainer = RouterExplainer(
        pipeline=Pipeline([("features", extractor), ("model", model)]),
        feature_names=list(FEATURE_NAMES),
    )
    return explainer, test_texts, y_test


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None)
    parser.add_argument(
        "--out", default=str(REPO_ROOT / "benchmarks" / "results" / "router_ope_frontier.csv")
    )
    args = parser.parse_args(argv)
    dataset = (
        Path(args.dataset)
        if args.dataset
        else REPO_ROOT / "benchmarks" / "data" / "router_queries.csv"
    )
    rows, baselines = run_ope(dataset, out_csv=Path(args.out))
    best = min(
        (
            r
            for r in rows
            if r["policy"] == "posttrain_forge_calibrated_lgbm"
            and isinstance(r["cost_per_1000_usd"], float)
            and isinstance(r["combined_accuracy_pct"], float)
        ),
        key=lambda r: float(r["cost_per_1000_usd"]) / max(1e-9, float(r["combined_accuracy_pct"])),
    )
    print(f"ope: wrote {len(rows)} rows to {args.out}; router knee row: {best}")
    print(f"baselines: {baselines}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

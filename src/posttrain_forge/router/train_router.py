"""Stratified 5-fold CV router trainer: LogReg vs LightGBM vs HistGBM/XGB.

Per fold: fit PromptFeatureExtractor on the TRAIN fold only (leak-free),
fit the model, predict held-out probabilities, then fit out-of-fold
calibrators (isotonic / Platt) on those held-out predictions. Metrics and
the winning calibrated pipeline are logged to MLflow 3.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from posttrain_forge.router.calibration import (
    apply_calibrator,
    brier_score,
    expected_calibration_error,
    fit_calibrator,
)
from posttrain_forge.router.features import PromptFeatureExtractor

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = REPO_ROOT / "benchmarks" / "data" / "router_queries.csv"
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "router_cv_calibration.csv"
MODEL_CSV_COLUMNS = [
    "model_family",
    "roc_auc",
    "pr_auc",
    "brier_raw",
    "brier_calibrated",
    "ece_raw",
    "ece_calibrated",
    "p99_inference_latency_ms",
]
CALIB_CSV_COLUMNS = [
    "model_family",
    "calibration_method",
    "brier_calibrated",
    "ece_calibrated",
    "roc_auc_calibrated",
]
MetricRow = dict[str, float | str]


def _load_dataset(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, list[dict[str, float]]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    texts = [str(row["query"]) for row in rows]
    # Label: can the small model handle this? (escalate when it cannot)
    y = 1 - np.array([int(row["small_model_correct"]) for row in rows])
    costs = [
        {
            "small_cost_usd": float(row["small_cost_usd"]),
            "frontier_cost_usd": float(row["frontier_cost_usd"]),
            "frontier_correct": int(row["frontier_model_correct"]),
        }
        for row in rows
    ]
    return texts, y, np.array([int(row["small_model_correct"]) for row in rows]), costs


def _build_model(family: str, seed: int) -> object:
    if family == "logreg":
        return LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    if family == "lightgbm":
        try:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=200,
                num_leaves=15,
                min_child_samples=40,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=seed,
                verbose=-1,
                n_jobs=1,
            )
        except ImportError as exc:
            raise RuntimeError("lightgbm not installed; pip install lightgbm") from exc
    if family == "histgbm_xgb":
        try:
            from xgboost import XGBClassifier  # [cuda] extra; optional

            return XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                reg_lambda=1.0,
                subsample=0.8,
                random_state=seed,
                n_jobs=1,
                verbosity=0,
            )
        except ImportError:
            return HistGradientBoostingClassifier(
                max_depth=4,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                l2_regularization=1.0,
                random_state=seed,
            )
    raise ValueError(f"unknown model family: {family}")


@dataclass
class FoldPrediction:
    """Out-of-fold predictions for one family."""

    oof_probs: np.ndarray
    y_true: np.ndarray
    fold_latency_ms: list[float]


def cross_validate_family(
    texts: list[str],
    y: np.ndarray,
    family: str,
    *,
    n_splits: int = 5,
    seed: int = 7,
) -> FoldPrediction:
    """Leak-free StratifiedKFold OOF probabilities for one family."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(texts))
    latencies: list[float] = []
    for train_idx, test_idx in skf.split(texts, y):
        train_texts = [texts[i] for i in train_idx]
        test_texts = [texts[i] for i in test_idx]
        extractor = PromptFeatureExtractor(svd_seed=seed)
        extractor.fit(train_texts)  # TRAIN FOLD ONLY (leak-free)
        x_train = extractor.transform(train_texts)
        x_test = extractor.transform(test_texts)
        model: Any = _build_model(family, seed)
        model.fit(x_train, y[train_idx])
        start = time.perf_counter()
        probs = np.asarray(model.predict_proba(x_test)[:, 1])
        latencies.append((time.perf_counter() - start) / len(test_texts) * 1000.0)
        oof[test_idx] = probs
    return FoldPrediction(oof_probs=oof, y_true=y, fold_latency_ms=latencies)


def evaluate_family(
    texts: list[str],
    y: np.ndarray,
    family: str,
    *,
    n_splits: int = 5,
    seed: int = 7,
) -> tuple[MetricRow, list[MetricRow]]:
    """OOF metrics + calibration rows for one family."""
    prediction = cross_validate_family(texts, y, family, n_splits=n_splits, seed=seed)
    raw = prediction.oof_probs
    rows: list[MetricRow] = []
    best: MetricRow | None = None
    for method in ("isotonic", "platt"):
        calibrator = fit_calibrator(raw, prediction.y_true, method=method)
        calibrated = apply_calibrator(calibrator, raw)
        row: MetricRow = {
            "model_family": family,
            "calibration_method": method,
            "brier_calibrated": round(brier_score(prediction.y_true, calibrated), 6),
            "ece_calibrated": round(expected_calibration_error(prediction.y_true, calibrated), 6),
            "roc_auc_calibrated": round(float(roc_auc_score(prediction.y_true, calibrated)), 6),
        }
        rows.append(row)
        if best is None or float(row["brier_calibrated"]) < float(best["brier_calibrated"]):
            best = row
    assert best is not None
    metrics: MetricRow = {
        "model_family": family,
        "roc_auc": round(float(roc_auc_score(prediction.y_true, raw)), 6),
        "pr_auc": round(float(average_precision_score(prediction.y_true, raw)), 6),
        "brier_raw": round(brier_score(prediction.y_true, raw), 6),
        "brier_calibrated": best["brier_calibrated"],
        "ece_raw": round(expected_calibration_error(prediction.y_true, raw), 6),
        "ece_calibrated": best["ece_calibrated"],
        "p99_inference_latency_ms": round(float(np.percentile(prediction.fold_latency_ms, 99)), 4),
    }
    return metrics, rows


def run_cv(
    dataset: Path | None = None,
    *,
    families: Sequence[str] = ("logreg", "lightgbm", "histgbm_xgb"),
    n_splits: int = 5,
    seed: int = 7,
    out_csv: Path | None = None,
    calib_csv: Path | None = None,
) -> tuple[list[MetricRow], list[MetricRow], str]:
    """Full CV comparison; returns (metric rows, calibration rows, winner)."""
    dataset = dataset or DEFAULT_DATASET
    texts, y, _, _ = _load_dataset(dataset)
    all_metrics: list[MetricRow] = []
    all_calib: list[MetricRow] = []
    for family in families:
        metrics, calib_rows = evaluate_family(texts, y, family, n_splits=n_splits, seed=seed)
        all_metrics.append(metrics)
        all_calib.extend(calib_rows)
        print(
            f"{family}: roc_auc={metrics['roc_auc']:.4f} "
            f"ece {metrics['ece_raw']:.4f} -> {metrics['ece_calibrated']:.4f} "
            f"brier {metrics['brier_raw']:.4f} -> {metrics['brier_calibrated']:.4f} "
            f"p99_lat={metrics['p99_inference_latency_ms']:.3f}ms"
        )
    winner = str(min(all_metrics, key=lambda m: float(m["brier_calibrated"]))["model_family"])
    if out_csv is not None:
        _write_csv(out_csv, MODEL_CSV_COLUMNS, all_metrics)
    if calib_csv is not None:
        _write_csv(calib_csv, CALIB_CSV_COLUMNS, all_calib)
    return all_metrics, all_calib, winner


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--out", default=str(DEFAULT_CSV))
    parser.add_argument(
        "--calib-out",
        default=str(REPO_ROOT / "benchmarks" / "results" / "router_calibration_methods.csv"),
    )
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--families",
        default="logreg,lightgbm,histgbm_xgb",
        help="Comma-separated model families to cross-validate",
    )
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    dataset = Path(args.dataset)
    if not dataset.is_file():
        from benchmarks.data.build_router_dataset import main as build_main

        build_main(["--out", str(dataset)])
    metrics, calib, winner = run_cv(
        dataset,
        families=tuple(f.strip() for f in args.families.split(",")),
        n_splits=args.splits,
        seed=args.seed,
        out_csv=Path(args.out),
        calib_csv=Path(args.calib_out),
    )
    print(f"winner: {winner}")
    if not args.no_mlflow:
        from posttrain_forge.tracking.mlflow_logger import MLflowLogger

        logger = MLflowLogger(experiment_name="router-cv")
        for row in metrics:
            clean = {k: float(v) for k, v in row.items() if k != "model_family"}
            logger.log_run(
                run_name=f"router-cv-{row['model_family']}",
                params={"model_family": row["model_family"], "splits": args.splits},
                metrics=clean,
                artifacts=[Path(args.out), Path(args.calib_out)],
                model_name=f"router-{row['model_family']}",
            )
        print("logged router CV runs to MLflow 3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Exact calibration math, calibrated metrics, SHAP, and latency tests."""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("sklearn")


def test_ece_perfectly_calibrated_is_zero() -> None:
    from posttrain_forge.router.calibration import expected_calibration_error

    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    assert expected_calibration_error(y, p, n_bins=15) == 0.0


def test_ece_hand_computed_fixture() -> None:
    from posttrain_forge.router.calibration import expected_calibration_error

    # Bin [0, .5): {0.2, 0.4} -> acc 0.0 conf 0.3; Bin [.5, 1]: {0.8, 0.9} -> acc 1.0 conf 0.85
    y = np.array([0, 0, 1, 1])
    p = np.array([0.2, 0.4, 0.8, 0.9])
    ece = expected_calibration_error(y, p, n_bins=2)
    expected = 0.5 * abs(0.0 - 0.3) + 0.5 * abs(1.0 - 0.85)
    assert ece == pytest.approx(expected)


def test_ece_edge_probabilities_landed_in_final_bin() -> None:
    from posttrain_forge.router.calibration import expected_calibration_error

    y = np.array([1, 1, 0, 0])
    p = np.array([1.0, 1.0, 1.0, 1.0])
    # Single bin: acc 0.5, conf 1.0 -> |0.5 - 1.0| = 0.5
    assert expected_calibration_error(y, p, n_bins=15) == pytest.approx(0.5)


def test_brier_score_exact() -> None:
    from posttrain_forge.router.calibration import brier_score

    y = np.array([0, 1])
    p = np.array([0.2, 0.8])
    assert brier_score(y, p) == pytest.approx((0.2**2 + 0.2**2) / 2)


def test_platt_and_isotonic_produce_valid_probs() -> None:
    from posttrain_forge.router.calibration import (
        apply_calibrator,
        brier_score,
        fit_calibrator,
    )

    rng = np.random.default_rng(0)
    p = np.clip(rng.normal(0.6, 0.2, 300), 0.01, 0.99)
    y = (p + rng.normal(0, 0.1, 300) > 0.6).astype(float)
    for method in ("isotonic", "platt"):
        calibrated = apply_calibrator(fit_calibrator(p, y, method=method), p)
        assert ((calibrated >= 0) & (calibrated <= 1)).all()
        assert brier_score(y, calibrated) < 0.5
    with pytest.raises(ValueError, match="unknown calibration method"):
        fit_calibrator(p, y, method="histogram")


@pytest.fixture(scope="module")
def cv_results(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Run a small CV to produce calibration CSVs (shared across tests)."""
    from benchmarks.data.build_router_dataset import main as build_main

    tmp = tmp_path_factory.mktemp("router_cv")
    dataset = tmp / "router_queries.csv"
    build_main(["--n", "500", "--out", str(dataset)])
    from posttrain_forge.router.train_router import run_cv

    run_cv(
        dataset,
        families=("logreg", "lightgbm"),
        n_splits=3,
        out_csv=tmp / "cv.csv",
        calib_csv=tmp / "calib.csv",
    )
    return tmp / "cv.csv", tmp / "calib.csv"


def test_calibration_preserves_auc_and_improves_ece(cv_results: tuple[Path, Path]) -> None:
    with cv_results[0].open(newline="", encoding="utf-8") as fh:
        metrics = {(r["model_family"]): r for r in csv.DictReader(fh)}
    with cv_results[1].open(newline="", encoding="utf-8") as fh:
        calib = list(csv.DictReader(fh))
    for family, row in metrics.items():
        rows = [r for r in calib if r["model_family"] == family]
        best_auc = max(float(r["roc_auc_calibrated"]) for r in rows)
        # ROC-AUC preserved (within small tolerance) after calibration.
        assert best_auc >= float(row["roc_auc"]) - 0.02
        assert float(row["ece_calibrated"]) <= float(row["ece_raw"]) + 0.02
        assert float(row["brier_calibrated"]) <= float(row["brier_raw"]) + 0.01


@pytest.fixture(scope="module")
def fitted_router(tmp_path_factory: pytest.TempPathFactory) -> object:
    from posttrain_forge.router.ope import fit_best_router_for_plot

    tmp = tmp_path_factory.mktemp("router_shap")
    dataset = tmp / "router_queries.csv"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "data" / "build_router_dataset.py"),
            "--n",
            "400",
            "--out",
            str(dataset),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    explainer, _, _ = fit_best_router_for_plot(dataset, "lightgbm", seed=7)
    return explainer


def test_explain_single_top3_finite_named(fitted_router: object) -> None:
    from posttrain_forge.router.features import FEATURE_NAMES

    names = {
        item[0]
        for item in fitted_router.explain_single(  # type: ignore[attr-defined]
            "```python\nWrite a function that must validate JSON schema output\n```"
        )
    }
    assert len(names) == 3
    assert names.issubset(set(FEATURE_NAMES))
    values = [
        v
        for _, v in fitted_router.explain_single(  # type: ignore[attr-defined]
            "What is 2+2?"
        )
    ]
    assert all(np.isfinite(values))


def test_p99_inference_latency_under_5ms(cv_results: tuple[Path, Path]) -> None:
    """Measured fold-level predict latency: p99 must stay under 5ms."""
    with cv_results[0].open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            assert float(row["p99_inference_latency_ms"]) < 5.0


def test_end_to_end_train_and_plot(tmp_path: Path) -> None:
    """train_router.py + plot_router.py complete cleanly on a tiny corpus.

    Tiny synthetic dataset (CPU-Safe CI invariant): LightGBM tests must stay
    fast on CI; committed repo manifests come from the full seeded run.
    """
    dataset = tmp_path / "router_queries.csv"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "data" / "build_router_dataset.py"),
            "--n",
            "500",
            "--out",
            str(dataset),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    cv_csv = tmp_path / "cv.csv"
    calib_csv = tmp_path / "calib.csv"
    ope_csv = tmp_path / "ope.csv"
    start = time.perf_counter()
    train = subprocess.run(
        [
            sys.executable,
            "-m",
            "posttrain_forge.router.train_router",
            "--no-mlflow",
            "--dataset",
            str(dataset),
            "--splits",
            "3",
            "--families",
            "logreg,lightgbm",
            "--out",
            str(cv_csv),
            "--calib-out",
            str(calib_csv),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert train.returncode == 0, train.stderr
    ope = subprocess.run(
        [
            sys.executable,
            "-m",
            "posttrain_forge.router.ope",
            "--dataset",
            str(dataset),
            "--out",
            str(ope_csv),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert ope.returncode == 0, ope.stderr
    png = tmp_path / "router.png"
    plot = subprocess.run(
        [
            sys.executable,
            "scripts/plot_router.py",
            "--dataset",
            str(dataset),
            "--calib-csv",
            str(calib_csv),
            "--ope-csv",
            str(ope_csv),
            "--out",
            str(png),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert plot.returncode == 0, plot.stderr
    assert png.is_file() and png.stat().st_size > 0
    assert time.perf_counter() - start < 120.0

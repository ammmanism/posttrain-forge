"""Integration benchmark + plot end-to-end smoke (subprocess, tiny scale)."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("torch")


def test_bench_and_plot_integration(tmp_path: Path) -> None:
    csv_path = tmp_path / "specialist_integration.csv"
    png_path = tmp_path / "frontier.png"
    bench = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "bench_integration.py"),
            "--out",
            str(csv_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert bench.returncode == 0, bench.stderr[-2000:]
    plot = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "plot_integration.py"),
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
        rows = {r["method"]: r for r in csv.DictReader(fh)}
    assert set(rows) == {
        "specialist_math_only",
        "specialist_code_only",
        "specialist_json_only",
        "linear_soup",
        "ties",
        "dare_ties",
        "heterogeneous_rank_svd_merge",
        "on_policy_distillation",
    }
    # See-saw signature: specialists win their own task; merges recover mean.
    assert float(rows["specialist_math_only"]["math_accuracy_pct"]) == 100.0
    assert float(rows["specialist_code_only"]["code_accuracy_pct"]) == 100.0
    assert float(rows["specialist_json_only"]["json_accuracy_pct"]) == 100.0
    merged_mean = float(rows["linear_soup"]["mean_accuracy_pct"])
    specialist_mean = float(rows["specialist_math_only"]["mean_accuracy_pct"])
    assert merged_mean >= specialist_mean

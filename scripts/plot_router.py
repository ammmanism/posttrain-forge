"""Publication-grade 3-panel router figure from committed CSVs + live SHAP.

Panel 1: reliability diagram raw vs calibrated (ECE annotated).
Panel 2: top-10 SHAP importance bar chart (from the fitted router).
Panel 3: OPE cost-vs-accuracy Pareto curves per policy.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIB_CSV = REPO_ROOT / "benchmarks" / "results" / "router_calibration_methods.csv"
DEFAULT_OPE_CSV = REPO_ROOT / "benchmarks" / "results" / "router_ope_frontier.csv"
DEFAULT_OUT = REPO_ROOT / "assets" / "router_shap_calibration.png"


def _ensure_dataset(dataset: Path) -> None:
    if not dataset.is_file():
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "benchmarks" / "data" / "build_router_dataset.py"),
                "--out",
                str(dataset),
            ],
            cwd=REPO_ROOT,
            check=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-csv", default=str(DEFAULT_CALIB_CSV))
    parser.add_argument("--ope-csv", default=str(DEFAULT_OPE_CSV))
    parser.add_argument(
        "--dataset", default=None, help="Router corpus CSV (defaults to the committed one)"
    )
    parser.add_argument("--n-shap", type=int, default=200, help="Rows used for SHAP importance")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    calib_path, ope_path = Path(args.calib_csv), Path(args.ope_csv)
    for path in (calib_path, ope_path):
        if not path.is_file() or path.stat().st_size == 0:
            print(f"plot_router: missing or empty CSV: {path}", file=sys.stderr)
            return 1
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel 1: reliability diagram raw vs calibrated (OOF LightGBM probs).
    dataset = (
        Path(args.dataset)
        if args.dataset
        else REPO_ROOT / "benchmarks" / "data" / "router_queries.csv"
    )
    _ensure_dataset(dataset)
    from posttrain_forge.router.calibration import (
        apply_calibrator,
        brier_score,
        expected_calibration_error,
        fit_calibrator,
    )
    from posttrain_forge.router.train_router import _load_dataset, cross_validate_family

    texts, y, _, _ = _load_dataset(dataset)
    prediction = cross_validate_family(texts, y, "lightgbm", seed=7)
    raw = prediction.oof_probs
    calibrator = fit_calibrator(raw, y, method="isotonic")
    calibrated = apply_calibrator(calibrator, raw)
    ece_raw = expected_calibration_error(y, raw)
    ece_cal = expected_calibration_error(y, calibrated)
    edges = np.linspace(0, 1, 11)
    centers = (edges[:-1] + edges[1:]) / 2
    for probs, label, style in (
        (raw, f"raw (ECE {ece_raw:.3f}, Brier {brier_score(y, raw):.3f})", "o--"),
        (calibrated, f"isotonic (ECE {ece_cal:.3f}, Brier {brier_score(y, calibrated):.3f})", "s-"),
    ):
        bin_ids = np.minimum(np.digitize(probs, edges[1:-1]), 9)
        frac_pos = [y[bin_ids == b].mean() if (bin_ids == b).any() else np.nan for b in range(10)]
        axes[0].plot(centers, frac_pos, style, label=label, markersize=4)
    axes[0].plot([0, 1], [0, 1], "k:", alpha=0.6)
    axes[0].set_xlabel("Predicted escalation probability")
    axes[0].set_ylabel("Observed escalation frequency")
    axes[0].set_title("Reliability (OOF LightGBM)")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    # Panel 2: top-10 SHAP importance from a fresh 80% fitted router.
    from posttrain_forge.router.ope import fit_best_router_for_plot

    explainer, test_texts, _ = fit_best_router_for_plot(dataset, "lightgbm", seed=7)
    test_texts = test_texts[: max(1, args.n_shap)]
    import shap

    features = explainer.pipeline.named_steps["features"].transform(test_texts)
    model = explainer.pipeline.named_steps["model"]
    values = np.asarray(shap.TreeExplainer(model).shap_values(features))
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[-1] > 1 else values[:, :, 0]
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[-10:]
    names = list(explainer.feature_names)
    axes[1].barh([names[i] for i in order], importance[order], color="#4c72b0")
    axes[1].set_xlabel("Mean |SHAP value|")
    axes[1].set_title("Top-10 SHAP importance")

    # Panel 3: OPE cost-vs-accuracy Pareto per policy.
    ope = pd.read_csv(ope_path)
    for policy, group in ope.groupby("policy"):
        axes[2].plot(
            group["combined_accuracy_pct"],
            group["cost_per_1000_usd"],
            marker="o",
            markersize=3,
            label=str(policy),
        )
    axes[2].set_xlabel("Combined accuracy (%)")
    axes[2].set_ylabel("Cost per 1,000 queries (USD)")
    axes[2].set_title("OPE: cost vs accuracy")
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"plot_router: wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Specialist-integration figure strictly from specialist_integration.csv.

Panels: grouped bars (method × task accuracy) and Math-vs-Code retention
scatter (diagonal = perfect retention of both specialists).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "specialist_integration.csv"
DEFAULT_OUT = REPO_ROOT / "assets" / "specialist_integration_frontier.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        print(
            f"plot_integration: missing or empty CSV: {csv_path}\n"
            "Run benchmarks/bench_integration.py first.",
            file=sys.stderr,
        )
        return 1
    frame = pd.read_csv(csv_path)
    required = {"method", "math_accuracy_pct", "code_accuracy_pct", "json_accuracy_pct"}
    if not required.issubset(frame.columns):
        print(
            f"plot_integration: CSV missing columns {required - set(frame.columns)}",
            file=sys.stderr,
        )
        return 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})

    tasks = ["math_accuracy_pct", "code_accuracy_pct", "json_accuracy_pct"]
    labels = ["Math", "Code", "JSON"]
    width = 0.8 / len(tasks)
    x_positions = range(len(frame))
    for offset, (column, label) in enumerate(zip(tasks, labels, strict=True)):
        axes[0].bar(
            [x + offset * width for x in x_positions],
            frame[column],
            width=width,
            label=label,
        )
    axes[0].set_xticks([x + width for x in x_positions])
    axes[0].set_xticklabels(frame["method"], rotation=24, ha="right", fontsize=8)
    axes[0].set_ylabel("Task accuracy (%)")
    axes[0].set_title("Cross-task accuracy by method")
    axes[0].set_ylim(0, 105)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].scatter(frame["code_accuracy_pct"], frame["math_accuracy_pct"], s=70, color="#4c72b0")
    for _, row in frame.iterrows():
        axes[1].annotate(
            str(row["method"]),
            (row["code_accuracy_pct"], row["math_accuracy_pct"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7,
        )
    axes[1].plot([0, 100], [0, 100], "k--", alpha=0.5)
    axes[1].set_xlabel("Code accuracy (%)")
    axes[1].set_ylabel("Math accuracy (%)")
    axes[1].set_title("Math-vs-Code retention (diagonal = perfect)")
    axes[1].set_xlim(-5, 105)
    axes[1].set_ylim(-5, 105)
    axes[1].grid(alpha=0.3)

    fig.suptitle("Multi-specialist integration: see-saw recovery")
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"plot_integration: wrote {out_path} from {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

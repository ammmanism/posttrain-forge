"""Promotion-gate visual report strictly from promotion_gate.csv.

Panels: baseline vs candidate Pass@1, paired delta with 95% CI, McNemar
p-value callout, and candidate P99 latency vs SLO budget bars.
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
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "promotion_gate.csv"
DEFAULT_OUT = REPO_ROOT / "assets" / "promotion_gate_report.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        print(f"plot_gate: missing or empty CSV: {csv_path}", file=sys.stderr)
        return 1
    frame = pd.read_csv(csv_path)
    required = {
        "decision",
        "baseline_pass1_pct",
        "candidate_pass1_pct",
        "delta",
        "ci_low",
        "ci_high",
        "mcnemar_p",
        "candidate_p99_ms",
        "slo_p99_ms",
    }
    if not required.issubset(frame.columns):
        print(f"plot_gate: CSV missing columns {required - set(frame.columns)}", file=sys.stderr)
        return 1
    row = frame.iloc[-1]  # latest gate decision
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))

    axes[0, 0].bar(
        ["baseline", "candidate"],
        [row["baseline_pass1_pct"], row["candidate_pass1_pct"]],
        color=["#7f7f7f", "#4c72b0"],
    )
    axes[0, 0].set_ylabel("Pass@1 (%)")
    axes[0, 0].set_title(f"Pass@1 — decision: {row['decision']}")
    axes[0, 0].grid(axis="y", alpha=0.3)

    delta = float(row["delta"]) * 100.0
    low = float(row["ci_low"]) * 100.0
    high = float(row["ci_high"]) * 100.0
    axes[0, 1].errorbar(
        [0],
        [delta],
        yerr=[[delta - low], [high - delta]],
        fmt="o",
        capsize=6,
        color="#4c72b0",
    )
    axes[0, 1].axhline(0, color="k", linestyle="--", alpha=0.6)
    axes[0, 1].set_ylabel("Accuracy delta (pp)")
    axes[0, 1].set_title(f"Paired delta 95% CI [{low:.2f}, {high:.2f}]")
    axes[0, 1].grid(alpha=0.3)

    p_value = float(row["mcnemar_p"])
    color = "#2ca02c" if p_value < 0.05 else "#d62728"
    axes[1, 0].bar(["McNemar p"], [p_value], color=color)
    axes[1, 0].axhline(0.05, color="red", linestyle="--", label="significance 0.05")
    axes[1, 0].set_title(f"McNemar exact p = {p_value:.4g}")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(axis="y", alpha=0.3)

    axes[1, 1].bar(
        ["candidate P99", "SLO budget"],
        [row["candidate_p99_ms"], row["slo_p99_ms"]],
        color=["#4c72b0", "#ff7f0e"],
    )
    axes[1, 1].set_ylabel("Latency (ms)")
    axes[1, 1].set_title("Candidate P99 vs SLO budget")
    axes[1, 1].grid(axis="y", alpha=0.3)

    fig.suptitle("MLflow 3 promotion gate report (latest decision)")
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"plot_gate: wrote {out_path} from {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

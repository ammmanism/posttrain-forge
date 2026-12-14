"""Test-time scaling frontier strictly from test_time_scaling.csv.

Panel 1: accuracy vs compute budget N per method (Oracle ceiling dashed).
Panel 2: headroom capture ratio vs verifier Spearman rho (one point per
method at its largest budget; RLVR single-pass at N=1).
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
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "test_time_scaling.csv"
DEFAULT_OUT = REPO_ROOT / "assets" / "test_time_scaling_frontier.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        print(f"plot_tts: missing or empty CSV: {csv_path}", file=sys.stderr)
        return 1
    frame = pd.read_csv(csv_path)
    required = {"method", "budget_n", "accuracy_pct", "headroom_capture_ratio", "spearman_rho"}
    if not required.issubset(frame.columns):
        print(f"plot_tts: CSV missing columns {required - set(frame.columns)}", file=sys.stderr)
        return 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    for method, group in frame.groupby("method"):
        style = "--" if method == "oracle_upper_bound" else "-"
        marker = "s" if method == "rlvr_single_pass" else "o"
        axes[0].plot(
            group["budget_n"],
            group["accuracy_pct"],
            style,
            marker=marker,
            markersize=4,
            label=str(method),
        )
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(sorted(frame["budget_n"].unique()))
    axes[0].set_xticklabels([str(int(v)) for v in sorted(frame["budget_n"].unique())])
    axes[0].set_xlabel("Compute budget N (candidates per prompt)")
    axes[0].set_ylabel("Exact accuracy (%)")
    axes[0].set_title("Accuracy vs inference compute budget")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    latest = frame.loc[frame.groupby("method")["budget_n"].idxmax()]
    axes[1].scatter(latest["spearman_rho"], latest["headroom_capture_ratio"], s=70, color="#4c72b0")
    for _, row in latest.iterrows():
        axes[1].annotate(
            str(row["method"]),
            (row["spearman_rho"], row["headroom_capture_ratio"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7,
        )
    axes[1].axvline(0.35, color="gray", linestyle=":", alpha=0.7)
    axes[1].axvline(0.70, color="gray", linestyle=":", alpha=0.7)
    axes[1].set_xlabel("Verifier Spearman rho")
    axes[1].set_ylabel("Headroom capture ratio")
    axes[1].set_title("Headroom capture vs verifier correlation")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Test-time compute scaling frontier (seeded simulation)")
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"plot_tts: wrote {out_path} from {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

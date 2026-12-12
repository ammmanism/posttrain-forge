"""Plot GRPO telemetry strictly from benchmarks/results/grpo_dpo_runs.csv.

Four panels: mean verifiable reward, KL divergence (k3), policy entropy,
and DAPO filtered-group ratio vs training step.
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
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "grpo_dpo_runs.csv"
DEFAULT_OUT = REPO_ROOT / "assets" / "grpo_dpo_dapo_curves.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        print(
            f"plot_rl_curves: missing or empty CSV: {csv_path}\n"
            "Run the smoke first: python -m posttrain_forge.rl.grpo --smoke",
            file=sys.stderr,
        )
        return 1
    frame = pd.read_csv(csv_path)
    required = {
        "step",
        "mean_reward",
        "kl_divergence",
        "policy_entropy",
        "filtered_group_ratio",
    }
    if not required.issubset(frame.columns):
        print(
            f"plot_rl_curves: CSV missing columns {required - set(frame.columns)}",
            file=sys.stderr,
        )
        return 1
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    panels = [
        ("mean_reward", "Mean verifiable reward"),
        ("kl_divergence", "KL divergence (k3 estimator)"),
        ("policy_entropy", "Policy entropy"),
        ("filtered_group_ratio", "Filtered group ratio (DAPO)"),
    ]
    variant = str(frame["variant"].iloc[0]) if "variant" in frame else "?"
    for ax, (column, title) in zip(axes.flat, panels, strict=True):
        ax.plot(frame["step"], frame[column], marker="o", markersize=3)
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"GRPO-family RLVR telemetry ({variant}, tiny CPU smoke)")
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"plot_rl_curves: wrote {out_path} from {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""GSPO-vs-GRPO stability + multi-turn comparison CSV and figure.

Runs the seeded precision-noise stability simulation and short multi-turn
training for both algorithms, exports
``benchmarks/results/gspo_vs_grpo_multiturn.csv``, and renders
``assets/gspo_multiturn_stability.png`` (ratio std, clipped fraction,
stability score, multi-turn win rate).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "gspo_vs_grpo_multiturn.csv"
DEFAULT_OUT = REPO_ROOT / "assets" / "gspo_multiturn_stability.png"
CSV_COLUMNS = [
    "algorithm",
    "importance_ratio_std",
    "clipped_fraction",
    "precision_noise_stability",
    "multiturn_win_rate_pct",
    "avg_turns_to_solve",
]


def build_comparison(steps: int = 6, seed: int = 0) -> list[dict[str, object]]:
    from posttrain_forge.rl.gspo import simulate_precision_noise
    from posttrain_forge.rl.multiturn_rl import MultiturnConfig, train_multiturn
    from posttrain_forge.training.tiny_lm import TinyCausalLM, TinyLMConfig

    stability = simulate_precision_noise(seed=seed)
    # Fast envs for the training demo (code-test task is exercised in env tests;
    # each of its tool calls spawns a sandbox subprocess).
    from posttrain_forge.rl.agent_env import default_tasks

    gym_tasks = [t for t in default_tasks() if t.kind != "tool_code"]
    rows: list[dict[str, object]] = []
    for algorithm in ("grpo", "gspo"):
        torch.manual_seed(seed)
        model = TinyCausalLM(TinyLMConfig(vocab_size=261, max_seq_len=512))
        result = train_multiturn(
            model,
            tasks=gym_tasks,
            config=MultiturnConfig(algorithm=algorithm, steps=steps, seed=seed),
        )
        stats = stability[algorithm]
        rows.append(
            {
                "algorithm": algorithm,
                "importance_ratio_std": round(float(stats["importance_ratio_std"]), 6),
                "clipped_fraction": round(float(stats["clipped_fraction"]), 6),
                "precision_noise_stability": round(float(stats["precision_noise_stability"]), 6),
                "multiturn_win_rate_pct": round(result.final_win_rate_pct, 4),
                "avg_turns_to_solve": round(result.avg_turns_to_solve, 4),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rows = build_comparison(steps=args.steps, seed=args.seed)
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    panels = [
        ("importance_ratio_std", "Importance-ratio std (lower=stabler)"),
        ("precision_noise_stability", "Precision-noise stability"),
        ("multiturn_win_rate_pct", "Multi-turn win rate (%)"),
    ]
    for ax, (column, title) in zip(axes, panels, strict=True):
        ax.bar(frame["algorithm"], frame[column], color=["#7f7f7f", "#4c72b0"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        for bar, value in zip(ax.patches, frame[column], strict=True):
            ax.annotate(
                f"{value:.3f}",
                (bar.get_x() + bar.get_width() / 2, value),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8,
            )
    fig.suptitle("GSPO vs token-level GRPO stability (seeded precision-noise simulation)")
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"plot_gspo_multiturn: wrote {out_path} and {csv_path}")
    for row in rows:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

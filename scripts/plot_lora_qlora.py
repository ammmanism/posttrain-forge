"""Plot the LoRA vs QLoRA tradeoff strictly from the committed ablation CSV.

Reads benchmarks/results/lora_vs_qlora.csv (fails if missing) and writes
assets/lora_vs_qlora_tradeoff.png: trainable share (%) vs eval perplexity.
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
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "lora_vs_qlora.csv"
DEFAULT_OUT = REPO_ROOT / "assets" / "lora_vs_qlora_tradeoff.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        print(
            f"plot_lora_qlora: missing or empty CSV: {csv_path}\n"
            "Run the ablation first: python -m posttrain_forge.training.lora_qlora --tiny",
            file=sys.stderr,
        )
        return 1
    frame = pd.read_csv(csv_path)
    required = {"method", "trainable_pct", "eval_perplexity", "final_eval_loss"}
    if not required.issubset(frame.columns):
        print(
            f"plot_lora_qlora: CSV missing columns {required - set(frame.columns)}", file=sys.stderr
        )
        return 1
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(frame["trainable_pct"], frame["eval_perplexity"], s=90, zorder=3)
    for _, row in frame.iterrows():
        ax.annotate(
            f"{row['method']}\n(ppl {row['eval_perplexity']:.1f})",
            (row["trainable_pct"], row["eval_perplexity"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("Trainable parameters (% of model)")
    ax.set_ylabel("Eval perplexity (lower is better)")
    ax.set_title("LoRA vs NF4 QLoRA tradeoff (tiny CPU ablation)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"plot_lora_qlora: wrote {out_path} from {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Deterministic curation funnel demo with injected adversarial rows.

Builds a seeded corpus, injects exact/near duplicates, hygiene violations,
and eval-contaminated leaks (all must be caught 100%), runs the curation
pipeline + verified RFT, exports the stage funnel CSV + audit JSONLs, and
renders the waterfall figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from posttrain_forge.curation.pipeline import CurationPipeline  # noqa: E402
from posttrain_forge.curation.rft import (  # noqa: E402
    RFTItem,
    build_rft_dataset,
    code_verifier,
    math_verifier,
)
from posttrain_forge.curation.schema import DataSample  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "benchmarks" / "results" / "data_curation_funnel.csv"
DEFAULT_OUT = REPO_ROOT / "assets" / "data_curation_funnel.png"
DEFAULT_KEPT = REPO_ROOT / "benchmarks" / "data" / "curation_kept.jsonl"
DEFAULT_REJECTED = REPO_ROOT / "benchmarks" / "data" / "curation_rejected.jsonl"

_WORD_POOL = [
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whisky",
    "xray",
    "yankee",
    "zulu",
    "river",
    "mountain",
    "ocean",
    "forest",
    "desert",
    "meadow",
    "harbor",
    "valley",
    "canyon",
    "glacier",
    "prairie",
    "amber",
    "basalt",
    "cobalt",
    "dune",
    "ember",
    "flint",
    "garnet",
    "harbor",
    "indigo",
    "jasper",
    "krill",
    "lagoon",
    "magma",
    "mesa",
    "nickel",
    "onyx",
    "pumice",
    "quartz",
    "ridge",
    "sable",
    "talus",
    "umber",
    "vesper",
    "willow",
    "yonder",
    "zephyr",
    "atlas",
    "birch",
    "cedar",
    "dahlia",
    "elmwood",
    "fern",
    "grove",
    "hazel",
    "iris",
    "juniper",
]


def _base_samples(rng: random.Random, n: int = 160) -> list[DataSample]:
    samples: list[DataSample] = []
    tasks = ("sft", "sft", "grpo", "multiturn")
    for i in range(n):
        words = rng.sample(_WORD_POOL, min(55, len(_WORD_POOL))) + [
            f"unique{i}",
            "answer",
            "carefully",
            "now",
            "please",
        ]
        samples.append(
            DataSample(
                id=f"base-{i}",
                task_type=tasks[i % len(tasks)],  # type: ignore[arg-type]
                prompt=" ".join(words),
                response=f"Verified answer for item {i} with explanation and final result.",
            )
        )
    return samples


def _paraphrase(text: str) -> str:
    words = text.split()
    words[5] = "swift" if words[5] != "swift" else "rapid"
    return " ".join(words)


def _eval_texts(rng: random.Random, n_leak: int = 8) -> list[str]:
    eval_pool = [
        "contamination",
        "benchmark",
        "heldout",
        "secret",
        "evaluation",
        "item",
        "omega",
        "sigma",
        "theta",
        "lambda",
        "kappa",
        "zeta",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
    ]
    texts = []
    for i in range(n_leak):
        words = rng.sample(eval_pool, 10) + [
            f"evalsecret{i}",
            "must",
            "recall",
            "exactly",
            "this",
            "heldout",
            "phrase",
            "verbatim",
            "now",
            "please",
        ]
        texts.append(" ".join(words))
    for i in range(12):  # clean held-out eval prompts (never in training)
        texts.append(" ".join(rng.sample(eval_pool, 12)) + f" clean{i}")
    return texts


def build_demo_corpus(seed: int = 7) -> tuple[list[DataSample], list[str], dict[str, list[str]]]:
    """Return (samples, eval_texts, injected_ids_by_kind) deterministically."""
    rng = random.Random(seed)
    base = _base_samples(rng, 160)
    injected: dict[str, list[str]] = {"exact": [], "near": [], "hygiene": [], "contamination": []}
    samples = list(base)

    for j in range(12):  # exact duplicates
        src = base[j]
        dup = DataSample(
            id=f"inj-exact-{j}", task_type="sft", prompt=src.prompt, response=src.response
        )
        injected["exact"].append(dup.id)
        samples.append(dup)
    for j in range(12):  # near-duplicate paraphrases
        src = base[20 + j]
        dup = DataSample(
            id=f"inj-near-{j}",
            task_type="sft",
            prompt=_paraphrase(src.prompt),
            response=src.response,
        )
        injected["near"].append(dup.id)
        samples.append(dup)
    hygiene_rows = [
        DataSample(id="inj-hygiene-empty", task_type="sft", prompt="q", response="   "),
        DataSample(
            id="inj-hygiene-loop",
            task_type="sft",
            prompt="q",
            response=" ".join(["repeat this phrase again"] * 6),
        ),
        DataSample(id="inj-hygiene-json", task_type="sft", prompt="q", response="{invalid json"),
        DataSample(
            id="inj-hygiene-trunc", task_type="sft", prompt="q", response="```python\ndef f(:"
        ),
    ]
    for row in hygiene_rows:
        injected["hygiene"].append(row.id)
        samples.append(row)

    eval_texts = _eval_texts(rng, 8)
    for j in range(8):  # contaminated: verbatim eval prompt embedded
        leak = DataSample(
            id=f"inj-contam-{j}",
            task_type="sft",
            prompt=f"please solve this {eval_texts[j]}",
            response="Leaked answer.",
        )
        injected["contamination"].append(leak.id)
        samples.append(leak)
    # Originals intentionally precede their injected duplicates: dedup keeps
    # the first occurrence, so order makes catch attribution deterministic.
    return samples, eval_texts, injected


def _rft_items_and_sampler(rng: random.Random):
    items: list[RFTItem] = []
    answers: dict[str, str] = {}
    for i in range(30):
        a, b = rng.randint(3, 60), rng.randint(3, 60)
        prompt = f"What is {a} + {b}? Box your answer."
        gold = str(a + b)
        answers[prompt] = gold
        items.append(RFTItem(id=f"math-{i}", prompt=prompt, gold=gold))
    for i in range(4):
        prompt = f"Write a Python function add(a, b) returning the sum (item {i})."
        items.append(
            RFTItem(
                id=f"code-{i}",
                prompt=prompt,
                test_snippets=("assert add(2, 3) == 5", "assert add(-1, 1) == 0"),
            )
        )

    def sampler(prompt: str) -> list[str]:
        if prompt in answers:
            gold = answers[prompt]
            wrong = str(int(gold) + 7)
            idx = int(prompt.split("?")[0].split()[-1]) if False else None
            del idx
            # Deterministic pattern by prompt hash bucket.
            bucket = sum(prompt.encode()) % 5
            if bucket == 4:
                return [f"\\boxed{{{wrong}}}", f"The answer is {wrong}."]
            return [
                f"\\boxed{{{gold}}}",
                f"\\boxed{{{wrong}}}",
                f"So the result is \\boxed{{{gold}}}",
            ]
        good = "def add(a, b):\n    return a + b\n"
        bad = "def add(a, b):\n    return a - b\n"
        return [good, bad] if "item 0" in prompt or "item 1" in prompt else [bad, bad]

    def verifier_for(item: RFTItem):
        if item.gold is not None:
            return math_verifier(item.gold)
        return code_verifier(list(item.test_snippets))

    return items, sampler, verifier_for


def run_demo(seed: int = 7):
    samples, eval_texts, injected = build_demo_corpus(seed)
    pipeline_result = CurationPipeline(seed=seed).run(samples, eval_texts)
    rng = random.Random(seed + 100)
    items, sampler, verifier_for = _rft_items_and_sampler(rng)
    rft_result = build_rft_dataset(items, sampler, verifier_for)
    return samples, eval_texts, injected, pipeline_result, rft_result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--funnel-csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--kept", default=str(DEFAULT_KEPT))
    parser.add_argument("--rejected", default=str(DEFAULT_REJECTED))
    args = parser.parse_args(argv)

    samples, _eval_texts, injected, result, rft_result = run_demo(args.seed)
    result.assert_accounted(len(samples))

    rejected_ids = {r.sample_id for r in result.rejected}
    catch_rates = {
        kind: (sum(1 for sample_id in ids if sample_id in rejected_ids) / len(ids) if ids else 1.0)
        for kind, ids in injected.items()
    }
    print(f"curation: kept={len(result.kept)} rejected={len(result.rejected)} total={len(samples)}")
    print(f"catch rates: {catch_rates}")
    print(f"contamination_rate: {result.contamination_rate:.4f}")
    print(
        f"rft stats: {rft_result.stats} "
        f"sft={len(rft_result.sft_samples)} pairs={len(rft_result.preference_samples)}"
    )

    funnel = [
        {
            "stage": str(row["stage"]),
            "input_count": int(row["input"]),
            "output_count": int(row["output"]),
            "rejected_count": int(row["rejected"]),
        }
        for row in result.funnel
    ]
    funnel.append(
        {
            "stage": "rft_verified_items",
            "input_count": int(rft_result.stats["items"]),
            "output_count": int(rft_result.stats["items_with_pass"]),
            "rejected_count": int(rft_result.stats["items_without_pass"]),
        }
    )

    csv_path = Path(args.funnel_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["stage", "input_count", "output_count", "rejected_count"]
        )
        writer.writeheader()
        writer.writerows(funnel)

    kept_path, rejected_path = Path(args.kept), Path(args.rejected)
    for path, records in (
        (kept_path, [s.to_dict() for s in result.kept]),
        (rejected_path, [r.to_dict() for r in result.rejected]),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record) + "\n")

    stages = [row["stage"] for row in funnel]
    outputs = [row["output_count"] for row in funnel]
    rejected_counts = [row["rejected_count"] for row in funnel]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(stages, outputs, color="#4c72b0")
    for bar, rejected_count in zip(bars, rejected_counts, strict=True):
        if rejected_count:
            ax.annotate(
                f"-{rejected_count}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=9,
                color="#c1272d",
            )
    ax.set_ylabel("Samples surviving stage")
    ax.set_title("Data curation funnel (seeded demo with injected adversarial rows)")
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"plot_curation: wrote {out_path}, {csv_path}, {kept_path}, {rejected_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

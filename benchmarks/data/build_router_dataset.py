"""Deterministic seeded router dataset: 2,500 labeled multi-domain queries.

Domains: math, Python coding, structured JSON, multi-hop QA. Success labels
contrast a tiny post-trained model (accuracy falls with complexity) against a
frontier model (near-ceiling). Token cost columns are transparent and exact.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import TypedDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "benchmarks" / "data" / "router_queries.csv"

FRONTIER_PER_1K_TOKENS_USD = 3.0
SMALL_PER_1K_TOKENS_USD = 0.06


class QueryItem(TypedDict):
    """One generated routing query with labels and token costs."""

    query: str
    gold: str
    domain: str
    small_model_correct: int
    frontier_model_correct: int
    small_model_tokens: int
    frontier_model_tokens: int


def _math(seed: random.Random, i: int) -> dict[str, str]:
    style = i % 4
    if style == 0:
        a, b = seed.randint(11, 99), seed.randint(11, 99)
        c, d = seed.randint(2, 20), seed.randint(2, 20)
        return {
            "query": f"Compute {a}*{b} + {c}*{d} and give the final numeric answer.",
            "gold": str(a * b + c * d),
            "domain": "math",
        }
    if style == 1:
        n = seed.randint(30, 200)
        return {
            "query": f"What is the largest prime factor of {n * 7 + 1}? Box your answer.",
            "gold": "7",
            "domain": "math",
        }
    if style == 2:
        num, den = seed.randint(3, 40), seed.randint(2, 39)
        return {
            "query": f"Simplify the fraction {num}/{den} and express it as a decimal.",
            "gold": f"{num / den:.6g}",
            "domain": "math",
        }
    a, b = seed.randint(3, 60), seed.randint(3, 60)
    return {
        "query": f"Solve for x: {a}x + {b} = {a * 5 + b}. Then report x.",
        "gold": "5",
        "domain": "math",
    }


def _python(seed: random.Random, i: int) -> dict[str, str]:
    style = i % 4
    if style == 0:
        return {
            "query": (
                "```python\n# implement a function is_palindrome(s: str) -> bool\n"
                "``` Write it, then test it on 'racecar'."
            ),
            "gold": "code",
            "domain": "python_coding",
        }
    if style == 1:
        n = seed.randint(5, 30)
        return {
            "query": f"Write a function that returns the sum of squares from 1..{n}. ```python```",
            "gold": "code",
            "domain": "python_coding",
        }
    if style == 2:
        return {
            "query": (
                "Refactor this code to be faster:\n```python\ndef f(xs):\n"
                "    out = []\n    for x in xs:\n        if x % 2 == 0:\n"
                "            out.append(x * x)\n    return out\n```\n"
                "Keep identical behavior."
            ),
            "gold": "code",
            "domain": "python_coding",
        }
    return {
        "query": "Implement binary search on a sorted list. Must handle empty input.",
        "gold": "code",
        "domain": "python_coding",
    }


def _json(seed: random.Random, i: int) -> dict[str, str]:
    keys = ["status", "items", "user", "created_at", "score", "tags"]
    k = seed.sample(keys, seed.randint(2, 4))
    return {
        "query": (
            f"Given {{'name': 'report', 'total': 12}}, produce a valid JSON object "
            f"with schema keys {k} matching the input values where applicable, "
            "and validate it against the schema."
        ),
        "gold": "json",
        "domain": "structured_json",
    }


def _multi_hop(seed: random.Random, i: int) -> dict[str, str]:
    places = ["Paris", "Rome", "Cairo", "Tokyo", "Lima", "Oslo", "Nairobi"]
    a, b = seed.sample(places, 2)
    return {
        "query": (
            f"What country is {a} in? Then, what country is {b} in? "
            "After that, how many letters are in the second country's name?"
        ),
        "gold": "reasoning",
        "domain": "multi_hop_qa",
    }


BUILDERS = (_math, _python, _json, _multi_hop)


def build_queries(n_queries: int = 2500, seed: int = 7) -> list[QueryItem]:
    """Deterministically generate labeled routing queries."""
    rng = random.Random(seed)
    queries: list[QueryItem] = []
    for i in range(n_queries):
        domain_builder = BUILDERS[i % len(BUILDERS)]
        base = domain_builder(rng, i)
        text = base["query"]
        # Complexity score drives the two success labels coherently.
        complexity = min(
            1.0,
            0.03 * len(text.split())
            + 0.08 * text.count("```") // 2
            + (0.15 if base["domain"] == "multi_hop_qa" else 0.0)
            + (0.1 if base["domain"] == "structured_json" else 0.0)
            + rng.uniform(0, 0.1),
        )
        p_small = max(0.03, 0.97 - 0.95 * complexity)
        p_frontier = min(0.99, 0.97 - 0.05 * complexity)
        item: QueryItem = {
            "query": base["query"],
            "gold": base["gold"],
            "domain": base["domain"],
            "small_model_correct": int(rng.random() < p_small),
            "frontier_model_correct": int(rng.random() < p_frontier),
            "small_model_tokens": 40 + int(6 * complexity * 40) + rng.randint(0, 30),
            "frontier_model_tokens": 80 + int(8 * complexity * 60) + rng.randint(0, 60),
        }
        queries.append(item)
    return queries


def write_csv(queries: list[QueryItem], path: Path) -> Path:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "query_id",
        "query",
        "domain",
        "gold",
        "small_model_correct",
        "frontier_model_correct",
        "small_model_tokens",
        "frontier_model_tokens",
        "small_cost_usd",
        "frontier_cost_usd",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i, item in enumerate(queries):
            writer.writerow(
                {
                    "query_id": i,
                    "query": item["query"],
                    "domain": item["domain"],
                    "gold": item["gold"],
                    "small_model_correct": item["small_model_correct"],
                    "frontier_model_correct": item["frontier_model_correct"],
                    "small_model_tokens": item["small_model_tokens"],
                    "frontier_model_tokens": item["frontier_model_tokens"],
                    "small_cost_usd": round(
                        item["small_model_tokens"] / 1000 * SMALL_PER_1K_TOKENS_USD, 6
                    ),
                    "frontier_cost_usd": round(
                        item["frontier_model_tokens"] / 1000 * FRONTIER_PER_1K_TOKENS_USD, 6
                    ),
                }
            )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    queries = build_queries(args.n, args.seed)
    path = write_csv(queries, Path(args.out))
    domains: dict[str, int] = {}
    for item in queries:
        domains[str(item["domain"])] = domains.get(str(item["domain"]), 0) + 1
    small_acc = sum(int(q["small_model_correct"]) for q in queries) / len(queries)
    frontier_acc = sum(int(q["frontier_model_correct"]) for q in queries) / len(queries)
    print(
        f"build_router_dataset: wrote {len(queries)} queries to {path}\n"
        f"domains={domains} small_acc={small_acc:.3f} frontier_acc={frontier_acc:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

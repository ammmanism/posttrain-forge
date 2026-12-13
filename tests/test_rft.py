"""RFT exports verified SFT + preference pairs; no-pass items are audited."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from posttrain_forge.curation.rft import (
    RFTItem,
    build_rft_dataset,
    code_verifier,
    math_verifier,
)
from posttrain_forge.rl.rewards import score_math_response

REPO_ROOT = Path(__file__).resolve().parents[1]


def _math_sampler(prompt: str) -> list[str]:
    if prompt.startswith("What is 2 + 2"):
        return [r"Answer \boxed{4}", r"\boxed{5}", "four"]
    if prompt.startswith("What is 10 + 10"):
        return [r"\boxed{99}", "twenty"]
    return [r"\boxed{1}"]


def _verifier_for(item: RFTItem):
    if item.gold is not None:
        return math_verifier(item.gold)
    return code_verifier(list(item.test_snippets))


def test_rft_emits_verified_sft_and_preference_pairs() -> None:
    items = [
        RFTItem(id="math-0", prompt="What is 2 + 2? Box it.", gold="4"),
        RFTItem(id="math-1", prompt="What is 10 + 10? Box it.", gold="20"),
    ]
    result = build_rft_dataset(items, _math_sampler, _verifier_for)
    # math-0: one verified pass -> 1 SFT + 1 preference pair; math-1: no pass.
    assert [s.response for s in result.sft_samples] == [r"Answer \boxed{4}"]
    assert result.sft_samples[0].provenance_chain[1]["stage"] == "rft_verify"
    assert len(result.preference_samples) == 1
    pair = result.preference_samples[0]
    assert score_math_response(pair.chosen or "", "4").correct
    assert not score_math_response(pair.rejected or "", "4").correct
    # Zero silent drops at item level: every item produced output or a record.
    assert result.stats["items"] == 2
    assert result.stats["items_with_pass"] == 1
    assert result.stats["items_without_pass"] == 1
    assert [r.sample_id for r in result.rejected] == ["math-1"]
    assert result.rejected[0].reason_code == "RFT_NO_VERIFIED_PASS"


def test_rft_code_verifier_sandboxed() -> None:
    good = "def add(a, b):\n    return a + b\n"
    bad = "def add(a, b):\n    return a - b\n"
    evil = "import os\ndef add(a, b):\n    return a + b\n"

    def sampler(prompt: str) -> list[str]:
        del prompt
        return [good, bad, evil]

    items = [
        RFTItem(
            id="code-0",
            prompt="Write add(a, b).",
            test_snippets=("assert add(2, 3) == 5",),
        )
    ]
    result = build_rft_dataset(items, sampler, _verifier_for)
    assert [s.response for s in result.sft_samples] == [good]
    assert result.preference_samples[0].chosen == good
    # The evil candidate is never chosen (AST-blocked -> score 0.0 -> failing).
    assert result.preference_samples[0].rejected in (bad, evil)


def test_rft_without_pairs() -> None:
    items = [RFTItem(id="math-0", prompt="What is 2 + 2? Box it.", gold="4")]
    result = build_rft_dataset(items, _math_sampler, _verifier_for, emit_pairs=False)
    assert result.preference_samples == []
    assert len(result.sft_samples) == 1


def test_plot_curation_end_to_end(tmp_path: Path) -> None:
    funnel_csv = tmp_path / "funnel.csv"
    png = tmp_path / "funnel.png"
    kept = tmp_path / "kept.jsonl"
    rejected = tmp_path / "rejected.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "plot_curation.py"),
            "--funnel-csv",
            str(funnel_csv),
            "--out",
            str(png),
            "--kept",
            str(kept),
            "--rejected",
            str(rejected),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "catch rates" in result.stdout and "'exact': 1.0" in result.stdout
    assert png.is_file() and png.stat().st_size > 0
    kept_rows = [json.loads(line) for line in kept.read_text(encoding="utf-8").splitlines()]
    rejected_rows = [json.loads(line) for line in rejected.read_text(encoding="utf-8").splitlines()]
    assert len(kept_rows) + len(rejected_rows) == 196  # zero silent drops
    assert all(r["reason_code"] for r in rejected_rows)
    import csv

    with funnel_csv.open(newline="", encoding="utf-8") as fh:
        funnel = list(csv.DictReader(fh))
    assert [row["stage"] for row in funnel] == [
        "raw",
        "hygiene",
        "exact_dedup",
        "minhash_dedup",
        "decontamination",
        "rft_verified_items",
    ]
    assert funnel[-2]["output_count"] == "160"

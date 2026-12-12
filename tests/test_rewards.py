"""Exact math verifier and sandbox security gate (no torch needed)."""

from __future__ import annotations

import time

import pytest

from posttrain_forge.rl.rewards import (
    evaluate_candidate,
    math_reward,
    normalize_answer,
    score_math_response,
    screen_code,
)


@pytest.mark.parametrize(
    ("response", "gold", "expected"),
    [
        (r"The answer is \boxed{0.5}", "1/2", 1.1),
        (r"\boxed{3/6}", "0.5", 1.1),
        (r"\boxed{-1.50}", "-3/2", 1.1),
        (r"\boxed{50\%}", "0.5", 1.1),
        (
            r"work \boxed{7}",
            "8",
            0.0,
        ),  # wrong answer, no strict format (text after? boxed at end -> bonus below)
        ("#### -42", "-42", 1.0),
        ("no answer here", "42", 0.0),
    ],
)
def test_math_reward_exactness(response: str, gold: str, expected: float) -> None:
    got = math_reward(response, gold)
    if expected == 0.0:
        assert got < 1.0  # wrong / missing: at most the 0.1 format bonus
    else:
        assert got == pytest.approx(expected)


def test_normalize_answer_fractions_decimals_signs() -> None:
    assert normalize_answer("2/4") == normalize_answer("0.5") == "1/2"
    assert normalize_answer("-0.25") == normalize_answer("-1/4")
    assert normalize_answer("$1,000.0") == "1000"
    assert normalize_answer("50%") == "1/2"


def test_format_bonus_requires_strict_final_boxed() -> None:
    strict = score_math_response(r"final answer \boxed{2}", "2")
    assert strict.correct and strict.format_bonus == 0.1 and strict.reward == 1.1
    trailing = score_math_response(r"\boxed{2} plus more text", "2")
    assert trailing.correct and trailing.format_bonus == 0.0 and trailing.reward == 1.0


@pytest.mark.parametrize(
    "code",
    [
        "import os\nos.system('echo hi')",
        "import subprocess",
        "import socket",
        "import shutil",
        "from pathlib import Path",
        "x = open('f')",
        "x = eval('1+1')",
        "exec('pass')",
        "x = __import__('os')",
    ],
)
def test_screen_code_blocks_forbidden(code: str) -> None:
    assert screen_code(code), f"expected violations for: {code!r}"


def test_screen_code_allows_plain_code() -> None:
    assert screen_code("def add(a, b):\n    return a + b\n") == []


GOOD = "def add(a, b):\n    return a + b\n"


def test_sandbox_scores_pass_fraction() -> None:
    assert evaluate_candidate(GOOD, ["assert add(2, 3) == 5"]) == 1.0
    score = evaluate_candidate(GOOD, ["assert add(2, 3) == 5", "assert add(2, 3) == 6"])
    assert score == 0.5


def test_sandbox_blocks_malicious_import() -> None:
    evil = "import os; os.system('echo pwned')\ndef add(a, b):\n    return a + b\n"
    assert evaluate_candidate(evil, ["assert add(1, 2) == 3"]) == 0.0
    assert evaluate_candidate("x = eval('1+1')\n", ["assert True"]) == 0.0


def test_sandbox_kills_infinite_loop_within_timeout() -> None:
    start = time.perf_counter()
    score = evaluate_candidate(
        "def spin():\n    while True:\n        pass\n", ["spin()"], timeout=1.0
    )
    elapsed = time.perf_counter() - start
    assert score == 0.0
    assert elapsed < 5.0  # killed by timeout, not hanging the suite

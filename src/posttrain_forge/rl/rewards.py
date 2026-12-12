"""Verifiable rewards: exact math checking + sandboxed Python unit tests.

Math: extract the final ``\\boxed{...}`` (or ``#### ...``) answer, normalize
fractions/decimals/signs exactly with ``fractions.Fraction``, reward exact
correctness plus a strict format bonus.

Code: candidate code is AST-screened (forbidden imports/builtins/names) and
executed only inside an isolated ``python -I`` subprocess with an empty
environment and a strict timeout — never in the host process (AGENTS.md
Sandbox Safety Law). Returns the exact pass fraction in [0, 1].
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

# --------------------------------------------------------------------------
# Exact math verifier
# --------------------------------------------------------------------------

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_HASHED_RE = re.compile(r"####\s*(.+)")


def extract_answer(text: str) -> str | None:
    """Return the final boxed answer, else the final ``####`` answer."""
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()
    hashed = [line.strip() for line in _HASHED_RE.findall(text) if line.strip()]
    return hashed[-1] if hashed else None


def normalize_answer(text: str) -> str:
    """Canonicalize a numeric answer exactly (fractions/decimals/signs)."""
    s = text.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\text", "").replace("\\%", "%")
    s = s.strip("$ ").replace(",", "").replace("−", "-").replace(" ", "")
    if s.endswith("%"):
        s = s[:-1]
        try:
            value = Fraction(s) / 100
            return _fraction_str(value)
        except (ValueError, ZeroDivisionError):
            return s.lower()
    try:
        return _fraction_str(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return re.sub(r"\s+", " ", s.lower()).strip()


def _fraction_str(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


@dataclass(frozen=True)
class MathRewardResult:
    """Breakdown of :func:`score_math_response`."""

    reward: float
    correct: bool
    format_bonus: float
    extracted: str | None


def _strict_format_ok(text: str) -> bool:
    """True iff the response ends with a single boxed answer."""
    stripped = text.rstrip().rstrip(".")
    matches = list(_BOXED_RE.finditer(stripped))
    if len(matches) != 1:
        return False
    return matches[0].end() == len(stripped)


def score_math_response(
    response: str,
    gold: str,
    *,
    correct_reward: float = 1.0,
    format_bonus_value: float = 0.1,
) -> MathRewardResult:
    """Exact-match reward (1.0) plus a strict-format bonus (0.1)."""
    extracted = extract_answer(response)
    correct = extracted is not None and normalize_answer(extracted) == normalize_answer(gold)
    bonus = format_bonus_value if _strict_format_ok(response) else 0.0
    return MathRewardResult(
        reward=(correct_reward if correct else 0.0) + bonus,
        correct=correct,
        format_bonus=bonus,
        extracted=extracted,
    )


def math_reward(response: str, gold: str) -> float:
    """Convenience float wrapper over :func:`score_math_response`."""
    return score_math_response(response, gold).reward


# --------------------------------------------------------------------------
# Sandboxed Python unit-test verifier
# --------------------------------------------------------------------------

FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "sys",
        "io",
        "urllib",
        "requests",
        "http",
        "threading",
        "multiprocessing",
        "ctypes",
        "importlib",
    }
)
FORBIDDEN_NAMES = frozenset(
    {"open", "eval", "exec", "__import__", "compile", "input", "globals", "locals", "vars"}
)

_RESULT_PREFIX = "RESULT_JSON:"


def screen_code(code: str) -> list[str]:
    """AST-screen *code*; return a list of violation descriptions."""
    violations: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    violations.append(f"forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                violations.append(f"forbidden import: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            violations.append(f"forbidden name: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            violations.append(f"forbidden dunder access: .{node.attr}")
    return violations


_RUNNER_TEMPLATE = """
import json

CANDIDATE = {candidate!r}
SNIPPETS = {snippets!r}

namespace: dict = {{"__builtins__": __builtins__}}
passed = 0
try:
    exec(CANDIDATE, namespace)
except Exception:
    print({prefix!r} + json.dumps({{"passed": 0, "total": len(SNIPPETS)}}))
    raise SystemExit(0)
for snippet in SNIPPETS:
    try:
        exec(snippet, namespace)
        passed += 1
    except Exception:
        pass
print({prefix!r} + json.dumps({{"passed": passed, "total": len(SNIPPETS)}}))
"""


def evaluate_candidate(
    candidate_code: str,
    test_snippets: list[str],
    *,
    timeout: float = 2.0,
) -> float:
    """Score candidate code by pass fraction, in an isolated subprocess.

    Forbidden code (AST screening) scores 0.0 without ever running. The
    runner is ``[sys.executable, "-I", script]`` with ``env={}`` and a strict
    ``timeout``; a timeout (e.g. infinite loop) scores 0.0.
    """
    if not test_snippets or screen_code(candidate_code):
        return 0.0
    runner = _RUNNER_TEMPLATE.format(
        candidate=candidate_code,
        snippets=list(test_snippets),
        prefix=_RESULT_PREFIX,
    )
    script_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".py", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(runner)
            script_path = Path(handle.name)
        completed = subprocess.run(
            [sys.executable, "-I", str(script_path)],
            timeout=timeout,
            env={},
            capture_output=True,
            text=True,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0.0
    finally:
        if script_path is not None:
            script_path.unlink(missing_ok=True)
    for line in reversed((completed.stdout or "").splitlines()):
        if line.startswith(_RESULT_PREFIX):
            payload = json.loads(line[len(_RESULT_PREFIX) :])
            total = int(payload["total"])
            return float(payload["passed"]) / total if total else 0.0
    return 0.0


def run_code_tests(candidate_code: str, test_code: str, *, timeout: float = 2.0) -> float:
    """Score candidate code against one harness snippet (see module docs).

    *test_code* runs in the same namespace after the candidate; use asserts.
    Pass fraction is 1.0 if the harness completes without raising, else 0.0.
    For fractional scoring, pass multiple snippets to :func:`evaluate_candidate`.
    """
    return evaluate_candidate(candidate_code, [test_code], timeout=timeout)

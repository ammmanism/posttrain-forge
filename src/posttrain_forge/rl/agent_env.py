"""Deterministic offline multi-turn tool-use gym (3-5 turns, verifiable).

Tasks: calculator math (safe AST evaluator, never ``eval``), sandboxed code
tests, and two-hop structured lookup ending in a schema-valid JSON answer.
Every trajectory carries a per-token ``action_mask``: 1 only on
model-generated thought/tool-call/final-answer tokens, 0 on prompt and
``<tool_response>`` observation tokens — RL gradients must never train the
model to predict tool outputs.
"""

from __future__ import annotations

import ast
import json
import operator
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from posttrain_forge.data.templates import ByteTokenizer
from posttrain_forge.rl.rewards import evaluate_candidate, normalize_answer

_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculate(expression: str) -> float:
    """Evaluate an arithmetic expression via AST walking (no eval/exec)."""
    tree = ast.parse(expression, mode="eval")

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left = visit(node.left)
            right = visit(node.right)
            op = _OPS[type(node.op)]
            return float(op(left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            operand = visit(node.operand)
            op = _OPS[type(node.op)]
            return float(op(operand))
        raise ValueError(f"forbidden expression node: {type(node).__name__}")

    return visit(tree)


@dataclass(frozen=True)
class AgentTask:
    """One verifiable gym task."""

    id: str
    kind: str  # "tool_math" | "tool_code" | "lookup_json"
    prompt: str
    expr: str | None = None
    gold: str | None = None
    solution_code: str | None = None
    test_snippets: tuple[str, ...] = ()
    store: dict[str, str] = field(default_factory=dict)
    hop_keys: tuple[str, ...] = ()


def default_tasks() -> list[AgentTask]:
    return [
        AgentTask(
            id="math-0",
            kind="tool_math",
            prompt="Compute 17 * 6 + 3. Use the calculator tool, then give the final answer.",
            expr="17*6+3",
            gold="105",
        ),
        AgentTask(
            id="math-1",
            kind="tool_math",
            prompt="Compute (94 - 58) / 4. Use the calculator tool, then give the final answer.",
            expr="(94-58)/4",
            gold="9",
        ),
        AgentTask(
            id="code-0",
            kind="tool_code",
            prompt="Implement add(a, b) returning the sum. Test your code with the tool.",
            solution_code="def add(a, b):\n    return a + b\n",
            test_snippets=("assert add(2, 3) == 5", "assert add(-1, 1) == 0"),
        ),
        AgentTask(
            id="lookup-0",
            kind="lookup_json",
            prompt="Find the capital city of the country where the Eiffel Tower stands. "
            "Use two lookups, then answer with JSON.",
            store={"eiffel_tower_country": "france", "france": "Paris"},
            hop_keys=("eiffel_tower_country", "france"),
        ),
    ]


@dataclass
class Trajectory:
    """Tokenized episode with observation-masked action tokens."""

    input_ids: list[int]
    action_mask: list[int]
    reward: float
    success: bool
    turns_used: int
    redundant_calls: int
    final_answer: str


def _execute_tool(task: AgentTask, call_body: str, seen: set[str]) -> tuple[str, bool]:
    """Execute one tool call; return (response_text, redundant)."""
    redundant = call_body in seen
    seen.add(call_body)
    tool, _, arg = call_body.partition(":")
    arg = arg.strip()
    if tool == "calc" and task.kind == "tool_math":
        try:
            value = safe_calculate(arg)
            result: object = int(value) if float(value).is_integer() else value
            return f"<tool_response>{result}</tool_response>", redundant
        except Exception as exc:  # malformed/forbidden expression
            return f"<tool_response>error: {exc}</tool_response>", redundant
    if tool == "lookup" and task.kind == "lookup_json":
        found = task.store.get(arg)
        if found is None:
            return "<tool_response>error: key not found</tool_response>", redundant
        return f"<tool_response>{found}</tool_response>", redundant
    if tool == "test" and task.kind == "tool_code":
        fraction = evaluate_candidate(arg, list(task.test_snippets))
        return f"<tool_response>pass_fraction={fraction}</tool_response>", redundant
    return "<tool_response>error: unknown tool</tool_response>", redundant


def _validate_final(task: AgentTask, final_text: str, code_fraction: float | None = None) -> bool:
    text = final_text.strip()
    if task.kind == "tool_math" and task.gold is not None:
        return normalize_answer(text) == normalize_answer(task.gold)
    if task.kind == "tool_code":
        if code_fraction is not None:
            return code_fraction >= 1.0
        return evaluate_candidate(text, list(task.test_snippets)) >= 1.0
    if task.kind == "lookup_json":
        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return False
        expected = task.store.get(task.hop_keys[-1]) if task.hop_keys else None
        return isinstance(payload, dict) and payload.get("answer") == expected
    return False


def collect_episode(
    task: AgentTask,
    tokenizer: ByteTokenizer | None = None,
    *,
    rng: random.Random | None = None,
    redundant_prob: float = 0.0,
    max_turns: int = 5,
) -> Trajectory:
    """Roll out the scripted policy in *task*'s env; build masked trajectory."""
    tokenizer = tokenizer or ByteTokenizer()
    rng = rng or random.Random(0)
    segments: list[tuple[str, bool]] = [(f"<|user|>\n{task.prompt}\n", False)]
    seen: set[str] = set()
    redundant = 0
    turns = 0

    def emit_call(thought: str, call_body: str) -> str:
        nonlocal redundant, turns
        segments.append((thought, True))
        segments.append((f"<tool_call>{call_body}</tool_call>\n", True))
        turns += 1
        response, is_redundant = _execute_tool(task, call_body, seen)
        redundant += int(is_redundant)
        segments.append((response + "\n", False))
        # Extract the payload inside the tool response for chaining.
        return response.removeprefix("<tool_response>").removesuffix("</tool_response>")

    final_answer = ""
    code_fraction: float | None = None
    if task.kind == "tool_math":
        emit_call("I will calculate this step by step.", f"calc: {task.expr}")
        if rng.random() < redundant_prob and turns < max_turns:
            emit_call("Let me double-check with the calculator.", f"calc: {task.expr}")
        final_answer = task.gold or ""
    elif task.kind == "tool_code":
        payload = emit_call("I will test my implementation.", f"test: {task.solution_code or ''}")
        code_fraction = (
            float(payload.removeprefix("pass_fraction="))
            if payload.startswith("pass_fraction=")
            else 0.0
        )
        if rng.random() < redundant_prob and turns < max_turns:
            payload = emit_call(
                "I will run the tests again to be sure.", f"test: {task.solution_code or ''}"
            )
            if payload.startswith("pass_fraction="):
                code_fraction = float(payload.removeprefix("pass_fraction="))
        final_answer = task.solution_code or ""
    elif task.kind == "lookup_json":
        first_key = task.hop_keys[0]
        intermediate = emit_call("I will look up the first hop.", f"lookup: {first_key}")
        if rng.random() < redundant_prob and turns < max_turns:
            emit_call("Let me repeat that lookup to confirm.", f"lookup: {first_key}")
        emit_call("Now the second hop.", f"lookup: {intermediate}")
        final_answer = json.dumps({"answer": task.store.get(task.hop_keys[-1], "")})

    segments.append((f"<final_answer>{final_answer}</final_answer>", True))
    success = _validate_final(task, final_answer, code_fraction) and turns <= max_turns
    reward = max(0.0, (1.0 if success else 0.0) - 0.05 * redundant)

    input_ids: list[int] = []
    action_mask: list[int] = []
    for text, is_action in segments:
        ids = tokenizer.encode(text)
        input_ids.extend(ids)
        action_mask.extend([1 if is_action else 0] * len(ids))
    return Trajectory(
        input_ids=input_ids,
        action_mask=action_mask,
        reward=reward,
        success=success,
        turns_used=turns,
        redundant_calls=redundant,
        final_answer=final_answer,
    )

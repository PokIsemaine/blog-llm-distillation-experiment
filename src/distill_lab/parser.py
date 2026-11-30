"""Strict Countdown answer parsing and scoring."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
EQUATION_RE = re.compile(r"^\s*(?P<left>.+?)\s*=\s*(?P<right>[+-]?\d+(?:\.\d+)?)\s*$")
NUMBER_RE = re.compile(r"\d+")


@dataclass(frozen=True)
class CountdownResult:
    parsed: bool
    uses_allowed_numbers: bool
    correct: bool
    expression: str | None
    value: float | None


def extract_expression(text: str) -> str | None:
    match = ANSWER_RE.search(text)
    if not match:
        return None
    expression = match.group(1).strip()
    if not expression:
        return None
    equation = EQUATION_RE.match(expression)
    return (equation.group("left") if equation else expression).strip()


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
    ):
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise ValueError("division by zero")
        return left / right
    raise ValueError(f"unsupported expression node: {type(node).__name__}")


def evaluate_expression(expression: str) -> float:
    tree = ast.parse(expression, mode="eval")
    return _evaluate(tree)


def score_completion(text: str, nums: list[int], target: int) -> CountdownResult:
    expression = extract_expression(text)
    if expression is None:
        return CountdownResult(False, False, False, None, None)

    used = [int(value) for value in NUMBER_RE.findall(expression)]
    allowed = sorted(int(value) for value in nums)
    uses_allowed = sorted(used) == allowed

    try:
        value = evaluate_expression(expression)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return CountdownResult(True, uses_allowed, False, expression, None)

    correct = uses_allowed and abs(value - target) < 1e-9
    return CountdownResult(True, uses_allowed, correct, expression, value)

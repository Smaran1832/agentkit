"""A calculator tool that evaluates arithmetic without using `eval()`.

`eval()` on model-supplied text is a code-execution vulnerability — a prompt
injection could get Claude to pass something other than arithmetic. Instead
we walk a restricted `ast` grammar that only permits numbers and the basic
operators, so the worst a malicious expression can do is fail to parse.
"""

from __future__ import annotations

import ast
import operator

from ..tool import tool

_OPS = {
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


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression and return the numeric result.

    Args:
        expression: A math expression using +, -, *, /, //, %, ** and
            parentheses, e.g. "47213 * 892" or "(3 + 4) / 2".
    """
    tree = ast.parse(expression, mode="eval")
    result = _eval_node(tree.body)
    return str(result)

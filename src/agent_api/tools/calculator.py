"""Calculator tool backed by a safe arithmetic evaluator.

LLMs are unreliable at arithmetic, so the agent delegates it. The expression
is parsed with :mod:`ast` and only whitelisted nodes are evaluated: no names
other than known constants/functions, no attribute access, no ``eval``.
"""

import ast
import math
import operator
from collections.abc import Callable
from typing import ClassVar

from pydantic import BaseModel, Field, JsonValue

from agent_api.tools.base import Tool, ToolError

MAX_LENGTH = 200
MAX_EXPONENT = 1000
MAX_MAGNITUDE = 1e100

_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_FUNCTIONS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "radians": math.radians,
    "degrees": math.degrees,
}


class CalculationError(ToolError):
    pass


def evaluate(expression: str) -> float:
    """Evaluate an arithmetic expression such as ``"(12.5 * 3) / sqrt(16)"``."""
    if len(expression) > MAX_LENGTH:
        raise CalculationError(f"Expression is too long (max. {MAX_LENGTH} characters)")
    # Accept the symbols people type: "^" for powers, the multiplication sign (U+00D7)
    # and the division sign (U+00F7).
    normalized = expression.replace("^", "**").replace("\u00d7", "*").replace("\u00f7", "/")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as error:
        raise CalculationError(f"Invalid expression: {expression!r}") from error
    result = _eval(tree.body)
    if not math.isfinite(result):
        raise CalculationError("The result is not a finite number")
    return result


def _eval(node: ast.AST) -> float:
    match node:
        case ast.Constant(value=bool()):
            raise CalculationError("Booleans are not numbers")
        case ast.Constant(value=int() | float() as value):
            return value
        case ast.Name(id=name) if name in _CONSTANTS:
            return _CONSTANTS[name]
        case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
            return _UNARY[type(op)](_eval(operand))
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            a, b = _eval(left), _eval(right)
            if isinstance(op, ast.Pow) and (abs(b) > MAX_EXPONENT or abs(a) > MAX_MAGNITUDE):
                raise CalculationError("Exponent too large")
            try:
                value = _BINARY[type(op)](a, b)
            except ZeroDivisionError as error:
                raise CalculationError("Division by zero") from error
            except OverflowError as error:
                raise CalculationError("The result is too large") from error
            if isinstance(value, complex):
                raise CalculationError("The result is a complex number")
            return value
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCTIONS:
            try:
                return float(_FUNCTIONS[name](*(_eval(arg) for arg in args)))
            except (TypeError, ValueError, OverflowError) as error:
                raise CalculationError(f"Invalid use of {name}(): {error}") from error
        case ast.Name(id=name) | ast.Call(func=ast.Name(id=name)):
            raise CalculationError(f"Unknown name {name!r}")
        case _:
            raise CalculationError(f"Unsupported syntax: {ast.unparse(node)!r}")


def _tidy(value: float) -> float | int:
    """Hide float noise (0.1 + 0.2 → 0.3) and show whole numbers as integers."""
    rounded = round(value, 10)
    return int(rounded) if rounded.is_integer() and abs(rounded) < 2**53 else rounded


class CalculatorArgs(BaseModel):
    expression: str = Field(
        description=(
            "Arithmetic expression, e.g. '(1200 * 0.15) + 30' or 'sqrt(2) * pi'. Supports "
            "+ - * / // % ** (or ^), parentheses, pi, e and functions: "
            + ", ".join(sorted(_FUNCTIONS))
        ),
        min_length=1,
    )


class CalculatorTool(Tool[CalculatorArgs]):
    name: ClassVar[str] = "calculator"
    description: ClassVar[str] = (
        "Evaluate an arithmetic expression exactly. Use it for any calculation instead of "
        "doing math yourself."
    )
    args_model = CalculatorArgs

    async def run(self, args: CalculatorArgs) -> JsonValue:
        return {"expression": args.expression, "result": _tidy(evaluate(args.expression))}

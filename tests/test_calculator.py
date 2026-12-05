import asyncio
import math

import pytest

from agent_api.tools import ToolRegistry
from agent_api.tools.calculator import CalculationError, CalculatorTool, evaluate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("2 ^ 10", 1024),
        ("2 ** -1", 0.5),
        ("7 // 2 + 7 % 2", 4),
        ("-(3 - 5)", 2),
        ("sqrt(16) + abs(-2)", 6),
        ("max(1, 5, 3) - min(4, 2)", 3),
        ("round(2.567, 2)", 2.57),
        ("cos(pi)", -1),
        ("log10(1000)", 3),
        ("3 \u00d7 4 \u00f7 2", 6),
        ("1_000 * 3", 3000),
    ],
)
def test_evaluates_expressions(expression: str, expected: float) -> None:
    assert math.isclose(evaluate(expression), expected)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("1 / 0", "Division by zero"),
        ("2 ** 100000", "Exponent too large"),
        ("10.0 ** 308 * 10", "not a finite number"),
        ("(-8) ** 0.5", "complex number"),
        ("sqrt(-1)", "Invalid use of sqrt()"),
        ("1 +", "Invalid expression"),
        ("x + 1", "Unknown name 'x'"),
        ("__import__('os').system('ls')", "Unsupported syntax"),
        ("__import__('os')", "Unknown name '__import__'"),
        ("(1).__class__", "Unsupported syntax"),
        ("[1, 2]", "Unsupported syntax"),
        ("True + 1", "Booleans are not numbers"),
        ("sqrt(x=4)", "Unknown name 'sqrt'"),
        ("1" * 201, "too long"),
    ],
)
def test_rejects_unsafe_or_invalid_expressions(expression: str, message: str) -> None:
    with pytest.raises(CalculationError, match=message):
        evaluate(expression)


def test_tool_returns_tidy_results() -> None:
    registry = ToolRegistry([CalculatorTool()])
    result = asyncio.run(registry.execute("calculator", {"expression": "0.1 + 0.2"}))
    assert result.output == {"expression": "0.1 + 0.2", "result": 0.3}

    whole = asyncio.run(registry.execute("calculator", {"expression": "10 / 4 * 2"}))
    assert whole.output == {"expression": "10 / 4 * 2", "result": 5}


def test_tool_reports_errors_to_the_agent() -> None:
    registry = ToolRegistry([CalculatorTool()])
    result = asyncio.run(registry.execute("calculator", {"expression": "1/0"}))
    assert not result.ok
    assert result.error == "Division by zero"

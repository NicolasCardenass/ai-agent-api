import asyncio
from typing import Any

import httpx2 as httpx

from agent_api.tools import ToolRegistry, ToolResult
from agent_api.tools.currency import CurrencyTool

RATES = {("usd", "brl"): 5.4321, ("eur", "usd"): 1.0875}


def fake_frankfurter(request: httpx.Request) -> httpx.Response:
    *_, base, quote = request.url.path.split("/")
    if (base, quote) not in RATES:
        return httpx.Response(422, json={"status": 422, "message": f"invalid currency: {quote}"})
    rate_date = request.url.params.get("date", "2026-12-04")
    return httpx.Response(
        200,
        json={
            "date": rate_date,
            "base": base.upper(),
            "quote": quote.upper(),
            "rate": RATES[(base, quote)],
        },
    )


def registry(handler: Any = fake_frankfurter) -> ToolRegistry:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return ToolRegistry([CurrencyTool(http)])


def call(tools: ToolRegistry, **arguments: object) -> ToolResult:
    return asyncio.run(tools.execute("convert_currency", arguments))


def test_converts_with_the_latest_rate() -> None:
    result = call(registry(), amount=150, from_currency="usd", to_currency=" BRL ")
    assert result.ok, result.error
    assert result.output == {
        "amount": 150,
        "from": "USD",
        "to": "BRL",
        "rate": 5.4321,
        "result": 814.82,  # 814.815 rounded half-even
        "rate_date": "2026-12-04",
    }


def test_uses_historical_rates() -> None:
    result = call(
        registry(), amount=10, from_currency="EUR", to_currency="USD", on_date="2025-01-02"
    )
    assert result.output["rate_date"] == "2025-01-02"  # type: ignore[index, call-overload]
    assert result.output["result"] == 10.88  # type: ignore[index, call-overload]


def test_same_currency_needs_no_request() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    result = call(registry(fail), amount=42.5, from_currency="BRL", to_currency="brl")
    assert result.output["result"] == 42.5  # type: ignore[index, call-overload]


def test_unknown_currency() -> None:
    result = call(registry(), amount=1, from_currency="USD", to_currency="XYZ")
    assert result.error == "No exchange rate available for USD → XYZ"


def test_invalid_arguments() -> None:
    assert "3-letter ISO 4217 code" in (
        call(registry(), amount=1, from_currency="dollar", to_currency="BRL").error or ""
    )
    assert "greater than 0" in (
        call(registry(), amount=-5, from_currency="USD", to_currency="BRL").error or ""
    )


def test_service_errors() -> None:
    down = registry(lambda request: httpx.Response(500))
    assert call(down, amount=1, from_currency="USD", to_currency="BRL").error == (
        "The exchange rate service is unavailable right now"
    )

    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    assert "unavailable" in (
        call(registry(offline), amount=1, from_currency="USD", to_currency="BRL").error or ""
    )

    odd = registry(lambda request: httpx.Response(200, json={"hello": "world"}))
    assert "unexpected response" in (
        call(odd, amount=1, from_currency="USD", to_currency="BRL").error or ""
    )

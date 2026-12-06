"""Currency conversion tool using Frankfurter (free reference rates, no API key)."""

import re
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any, ClassVar

import httpx2 as httpx
from pydantic import BaseModel, Field, JsonValue, field_validator

from agent_api.tools.base import Tool, ToolError

RATE_URL = "https://api.frankfurter.dev/v2/rate/{base}/{quote}"

CurrencyCode = str


def _currency(value: str) -> str:
    code = value.strip().upper()
    if not re.fullmatch(r"[A-Z]{3}", code):
        raise ValueError("Use a 3-letter ISO 4217 code such as USD, EUR or BRL")
    return code


class CurrencyArgs(BaseModel):
    amount: float = Field(gt=0, le=1e12, description="Amount to convert")
    from_currency: CurrencyCode = Field(description="ISO 4217 code to convert from, e.g. USD")
    to_currency: CurrencyCode = Field(description="ISO 4217 code to convert to, e.g. BRL")
    on_date: date | None = Field(
        default=None, description="Historical date (YYYY-MM-DD); omit for the latest rate"
    )

    _codes = field_validator("from_currency", "to_currency")(_currency)


class CurrencyTool(Tool[CurrencyArgs]):
    name: ClassVar[str] = "convert_currency"
    description: ClassVar[str] = (
        "Convert an amount between currencies using official reference exchange rates "
        "(latest working day, or a past date)."
    )
    args_model = CurrencyArgs

    def __init__(self, http: httpx.AsyncClient) -> None:
        self.http = http

    async def run(self, args: CurrencyArgs) -> JsonValue:
        if args.from_currency == args.to_currency:
            rate, rate_date = Decimal(1), (args.on_date or date.today()).isoformat()
        else:
            rate, rate_date = await self._rate(args.from_currency, args.to_currency, args.on_date)
        # Decimal avoids float drift when multiplying money; round half-even like banks do.
        converted = (Decimal(str(args.amount)) * rate).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_EVEN
        )
        return {
            "amount": args.amount,
            "from": args.from_currency,
            "to": args.to_currency,
            "rate": float(rate),
            "result": float(converted),
            "rate_date": rate_date,
        }

    async def _rate(self, base: str, quote: str, on: date | None) -> tuple[Decimal, str]:
        params = {"date": on.isoformat()} if on else {}
        try:
            response = await self.http.get(
                RATE_URL.format(base=base.lower(), quote=quote.lower()), params=params
            )
        except httpx.HTTPError as error:
            raise ToolError("The exchange rate service is unavailable right now") from error

        if response.status_code in (404, 422):
            raise ToolError(f"No exchange rate available for {base} → {quote}")
        if response.is_error:
            raise ToolError("The exchange rate service is unavailable right now")
        data: dict[str, Any] = response.json()
        if "rate" not in data:
            raise ToolError("The exchange rate service returned an unexpected response")
        return Decimal(str(data["rate"])), str(data.get("date", on or ""))

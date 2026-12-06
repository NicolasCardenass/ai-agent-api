"""Weather tool using Open-Meteo (free, no API key).

Two calls: the geocoding API turns a place name into coordinates, then the
forecast API returns current conditions and a short daily forecast.
"""

from typing import Any, ClassVar

import httpx2 as httpx
from pydantic import BaseModel, Field, JsonValue

from agent_api.tools.base import Tool, ToolError

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

CURRENT_VARIABLES = (
    "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code"
)
DAILY_VARIABLES = "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"

# WMO weather interpretation codes used by Open-Meteo.
WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def describe(code: int | None) -> str:
    return WEATHER_CODES.get(code, "unknown") if code is not None else "unknown"


class WeatherArgs(BaseModel):
    location: str = Field(
        min_length=2,
        max_length=100,
        description="City or place name, optionally with country, e.g. 'Uberlândia, Brazil'",
    )
    days: int = Field(default=3, ge=1, le=7, description="Days of daily forecast, today included")


class WeatherTool(Tool[WeatherArgs]):
    name: ClassVar[str] = "get_weather"
    description: ClassVar[str] = (
        "Get the current weather and a daily forecast (up to 7 days) for a place. "
        "Temperatures are in °C, wind in km/h."
    )
    args_model = WeatherArgs

    def __init__(self, http: httpx.AsyncClient) -> None:
        self.http = http

    async def run(self, args: WeatherArgs) -> JsonValue:
        place = await self._geocode(args.location)
        forecast = await self._get(
            FORECAST_URL,
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": CURRENT_VARIABLES,
                "daily": DAILY_VARIABLES,
                "forecast_days": args.days,
                "timezone": "auto",
            },
        )
        current = forecast.get("current", {})
        daily = forecast.get("daily", {})
        return {
            "location": ", ".join(
                part
                for part in (place.get("name"), place.get("admin1"), place.get("country"))
                if part
            ),
            "current": {
                "time": current.get("time"),
                "temperature_c": current.get("temperature_2m"),
                "feels_like_c": current.get("apparent_temperature"),
                "humidity_percent": current.get("relative_humidity_2m"),
                "wind_kmh": current.get("wind_speed_10m"),
                "conditions": describe(current.get("weather_code")),
            },
            "daily": [
                {
                    "date": date,
                    "conditions": describe(code),
                    "min_c": low,
                    "max_c": high,
                    "precipitation_chance_percent": rain,
                }
                for date, code, low, high, rain in zip(
                    daily.get("time", []),
                    daily.get("weather_code", []),
                    daily.get("temperature_2m_min", []),
                    daily.get("temperature_2m_max", []),
                    daily.get("precipitation_probability_max", []),
                    strict=False,
                )
            ],
        }

    async def _geocode(self, location: str) -> dict[str, Any]:
        # The geocoder matches a place name only, so search with the part before the comma
        # and use the rest ("Brazil") to pick among homonyms.
        name, _, hint = location.partition(",")
        data = await self._get(
            GEOCODING_URL, {"name": name.strip(), "count": 10, "language": "en", "format": "json"}
        )
        results: list[dict[str, Any]] = data.get("results") or []
        if not results:
            raise ToolError(f"Couldn't find a place called {location!r}")
        hint = hint.strip().lower()
        if hint:
            for result in results:
                labels = (
                    result.get("country", ""),
                    result.get("admin1", ""),
                    result.get("country_code", ""),
                )
                if any(hint == label.lower() for label in labels if label):
                    return result
        return results[0]

    async def _get(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self.http.get(url, params=params)
            response.raise_for_status()
            data: dict[str, Any] = response.json()
        except httpx.HTTPError as error:
            raise ToolError("The weather service is unavailable right now") from error
        return data

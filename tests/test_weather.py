import asyncio
from typing import Any

import httpx2 as httpx
import pytest

from agent_api.tools import ToolRegistry, ToolResult
from agent_api.tools.weather import WeatherTool, describe

PLACES = {
    "results": [
        {
            "name": "Paris",
            "latitude": 33.66,
            "longitude": -95.55,
            "country": "United States",
            "admin1": "Texas",
            "country_code": "US",
        },
        {
            "name": "Paris",
            "latitude": 48.85,
            "longitude": 2.35,
            "country": "France",
            "admin1": "Île-de-France",
            "country_code": "FR",
        },
    ]
}

FORECAST = {
    "current": {
        "time": "2026-12-06T15:00",
        "temperature_2m": 8.4,
        "apparent_temperature": 6.1,
        "relative_humidity_2m": 81,
        "wind_speed_10m": 14.2,
        "weather_code": 3,
    },
    "daily": {
        "time": ["2026-12-06", "2026-12-07"],
        "weather_code": [3, 61],
        "temperature_2m_min": [4.0, 5.2],
        "temperature_2m_max": [9.1, 10.3],
        "precipitation_probability_max": [10, 80],
    },
}


def make_registry(handler: Any) -> tuple[ToolRegistry, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        result: httpx.Response = handler(request)
        return result

    http = httpx.AsyncClient(transport=httpx.MockTransport(record))
    return ToolRegistry([WeatherTool(http)]), requests


def fake_api(request: httpx.Request) -> httpx.Response:
    if request.url.host == "geocoding-api.open-meteo.com":
        name = request.url.params["name"]
        return httpx.Response(200, json=PLACES if name == "Paris" else {})
    return httpx.Response(200, json=FORECAST)


def call(registry: ToolRegistry, **arguments: object) -> ToolResult:
    return asyncio.run(registry.execute("get_weather", arguments))


def test_returns_current_conditions_and_daily_forecast() -> None:
    registry, requests = make_registry(fake_api)
    result = call(registry, location="Paris, France", days=2)

    assert result.ok, result.error
    assert result.output == {
        "location": "Paris, Île-de-France, France",
        "current": {
            "time": "2026-12-06T15:00",
            "temperature_c": 8.4,
            "feels_like_c": 6.1,
            "humidity_percent": 81,
            "wind_kmh": 14.2,
            "conditions": "overcast",
        },
        "daily": [
            {
                "date": "2026-12-06",
                "conditions": "overcast",
                "min_c": 4.0,
                "max_c": 9.1,
                "precipitation_chance_percent": 10,
            },
            {
                "date": "2026-12-07",
                "conditions": "slight rain",
                "min_c": 5.2,
                "max_c": 10.3,
                "precipitation_chance_percent": 80,
            },
        ],
    }
    forecast_params = requests[1].url.params
    assert forecast_params["latitude"] == "48.85"
    assert forecast_params["forecast_days"] == "2"
    assert forecast_params["timezone"] == "auto"


def test_uses_the_first_match_without_a_hint() -> None:
    registry, _ = make_registry(fake_api)
    result = call(registry, location="Paris")
    assert result.output["location"] == "Paris, Texas, United States"  # type: ignore[index, call-overload]


def test_unknown_place() -> None:
    registry, _ = make_registry(fake_api)
    assert call(registry, location="Atlantis").error == "Couldn't find a place called 'Atlantis'"


@pytest.mark.parametrize(
    "failure",
    [
        lambda request: httpx.Response(503),
        lambda request: (_ for _ in ()).throw(httpx.ConnectError("offline", request=request)),
    ],
)
def test_service_errors_are_reported(failure: Any) -> None:
    registry, _ = make_registry(failure)
    assert call(registry, location="Paris").error == "The weather service is unavailable right now"


def test_validates_arguments() -> None:
    registry, requests = make_registry(fake_api)
    assert "less than or equal to 7" in (call(registry, location="Paris", days=30).error or "")
    assert requests == []


def test_describe_weather_codes() -> None:
    assert describe(95) == "thunderstorm"
    assert describe(1234) == "unknown"
    assert describe(None) == "unknown"

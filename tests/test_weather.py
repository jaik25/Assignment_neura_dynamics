import pytest
from src.nodes.weather_node import fetch_weather_for_city


class DummyResponse:
    def __init__(self, json_data, status_code=200):
        self._json = json_data
        self.status_code = status_code

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code != 200:
            raise Exception("HTTP error")


def test_fetch_weather(monkeypatch):
    sample = {
        "name": "Testville",
        "weather": [{"description": "clear sky"}],
        "main": {"temp": 21.5},
    }

    def fake_get(url, params, timeout):
        return DummyResponse(sample)

    monkeypatch.setattr("requests.get", fake_get)
    out = fetch_weather_for_city("Testville")
    assert out["city"] == "Testville"
    assert "clear" in out["weather"]

import requests
from ..config import OPENWEATHER_API_KEY


def fetch_weather_for_city(city: str, api_key: str | None = None) -> dict:
    """Call OpenWeatherMap API and return structured summary."""
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city, "units": "metric"}
    key = api_key if api_key is not None else OPENWEATHER_API_KEY
    if key:
        params["appid"] = key
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        # Minimal formatting
        return {
            "city": data.get("name"),
            "weather": data.get("weather", [{}])[0].get("description"),
            "temp_c": data.get("main", {}).get("temp"),
            "raw": data,
        }
    except requests.HTTPError as e:
        # Provide helpful error messages for common issues (e.g., 401 Unauthorized)
        status = getattr(e.response, "status_code", None) if hasattr(e, "response") else None
        if status == 401:
            return {"error": "Unauthorized: invalid or missing OPENWEATHER_API_KEY", "status_code": 401, "raw": getattr(e, "response", None)}
        return {"error": f"HTTP error: {e}", "status_code": status, "raw": getattr(e, "response", None)}
    except Exception as exc:
        return {"error": f"Request failed: {exc}", "status_code": None, "raw": None}

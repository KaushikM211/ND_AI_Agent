import requests
import logging
from nd_conversation_agent.schemas import WeatherResponse
from nd_conversation_agent.settings import settings

logger = logging.getLogger(__name__)


class WeatherTool:
    """Tool for fetching real-time weather data."""

    def __init__(self):
        self.api_key = settings.openweather_api_key
        self.base_url = "http://api.openweathermap.org/data/2.5/weather"
        self.timeout = 10

    def get_weather(self, location: str) -> WeatherResponse:
        """
        Fetch current weather data for a location.

        Args:
            location: City name or location

        Returns:
            WeatherResponse: Structured weather data
        """
        if not self.api_key:
            return self._error_response("OpenWeather API key not configured")

        try:
            params = {"q": location, "appid": self.api_key, "units": "metric"}
            response = requests.get(self.base_url, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()

            return WeatherResponse(
                location=data.get("name", location),
                current_temp=data["main"]["temp"],
                humidity=data["main"]["humidity"],
                description=data["weather"][0]["description"],
                wind_speed=data["wind"]["speed"],
                hourly=None,  # Can be populated later if hourly API is used
                daily=None,  # Can be populated later if daily API is used
                success=True,
                error=None,
            )

        except requests.exceptions.RequestException as e:
            logger.error(f"Weather API request failed: {e}")
            return self._error_response(f"Failed to fetch weather data: {str(e)}")
        except (KeyError, IndexError) as e:
            logger.error(f"Unexpected API response format: {e}")
            return self._error_response(f"Unexpected API response format: {str(e)}")

    def _error_response(self, error_message: str) -> WeatherResponse:
        """Return a structured error response."""
        return WeatherResponse(
            location="",
            current_temp=0.0,
            humidity=0,
            description="",
            wind_speed=0.0,
            hourly=None,
            daily=None,
            success=False,
            error=error_message,
        )

    def as_langchain_tool(self):
        """Convert to LangChain tool."""
        from langchain.tools import Tool

        return Tool(
            name="weather_tool",
            description="Get current weather information for a location. Input should be a city name.",
            func=self.get_weather,
        )

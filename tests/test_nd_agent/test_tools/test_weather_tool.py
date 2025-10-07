import pytest
import requests
from unittest.mock import Mock, patch
from nd_conversation_agent.tools import WeatherTool
from nd_conversation_agent.schemas import WeatherResponse


class TestWeatherTool:
    @pytest.fixture
    def weather_tool(self):
        """Create WeatherTool instance"""
        return WeatherTool()

    def test_weather_tool_initialization(self, weather_tool):
        """Test weather tool initialization"""
        assert weather_tool is not None
        assert hasattr(weather_tool, "api_key")
        assert hasattr(weather_tool, "base_url")
        assert weather_tool.timeout == 10

    @patch("nd_conversation_agent.tools.weather_tool.requests.get")
    def test_get_weather_success(self, mock_get, weather_tool):
        """Test successful weather data retrieval"""
        # Mock successful API response
        mock_response = Mock()
        mock_response.json.return_value = {
            "name": "London",
            "main": {"temp": 15.5, "humidity": 80},
            "weather": [{"description": "cloudy"}],
            "wind": {"speed": 5.0},
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result: WeatherResponse = weather_tool.get_weather("London")

        assert isinstance(result, WeatherResponse)
        assert result.location == "London"
        assert result.current_temp == 15.5
        assert result.humidity == 80
        assert result.description == "cloudy"
        assert result.wind_speed == 5.0
        assert result.success is True
        assert result.error is None

        mock_get.assert_called_once_with(
            weather_tool.base_url,
            params={"q": "London", "appid": weather_tool.api_key, "units": "metric"},
            timeout=10,
        )

    @patch("nd_conversation_agent.tools.weather_tool.requests.get")
    def test_get_weather_api_error(self, mock_get, weather_tool):
        """Test weather API error handling"""
        mock_get.side_effect = requests.exceptions.RequestException("API unavailable")

        result: WeatherResponse = weather_tool.get_weather("London")

        assert result.success is False
        assert "API unavailable" in result.error
        assert result.location == ""
        assert result.current_temp == 0.0

    @patch("nd_conversation_agent.tools.weather_tool.requests.get")
    def test_get_weather_invalid_response(self, mock_get, weather_tool):
        """Test handling of invalid API response"""
        mock_response = Mock()
        mock_response.json.return_value = {"invalid": "response"}
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response

        result: WeatherResponse = weather_tool.get_weather("London")

        assert result.success is False
        assert "Unexpected API response format" in result.error

    def test_get_weather_no_api_key(self, weather_tool):
        """Test behavior when API key is not configured"""
        weather_tool.api_key = None

        result: WeatherResponse = weather_tool.get_weather("London")

        assert result.success is False
        assert "API key not configured" in result.error

    def test_as_langchain_tool(self, weather_tool):
        """Test conversion to LangChain tool"""
        langchain_tool = weather_tool.as_langchain_tool()

        assert langchain_tool.name == "weather_tool"
        assert "weather" in langchain_tool.description.lower()
        assert hasattr(langchain_tool, "func")
        assert callable(langchain_tool.func)

    def test_error_response_creation(self, weather_tool):
        """Test error response creation"""
        error_message = "Test error"
        result: WeatherResponse = weather_tool._error_response(error_message)

        assert result.success is False
        assert result.error == error_message
        assert result.location == ""
        assert result.current_temp == 0.0
        assert result.humidity == 0

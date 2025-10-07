from typing import Dict, Any, List, Optional, TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages
from enum import Enum
from pydantic import BaseModel


def add_metadata(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two metadata dictionaries."""
    return {**left, **right}


class GraphState(TypedDict, total=False):
    """State of the LangGraph workflow."""

    messages: Annotated[List[BaseMessage], add_messages]
    should_continue: bool
    checker: bool
    checker_reason: str | None
    checker_retries: int = 0
    metadata: Annotated[Dict[str, Any], add_metadata]


class AgentResponse(BaseModel):
    """Agent Response"""

    response: str
    source: str
    context: Dict[str, Any]
    tools_used: List[str]


class NodeType(Enum):
    """Types of nodes in a LangGraph workflow."""

    LANGUAGE_DETECTOR = "language_detector"
    REACT_AGENT = "react_agent"
    RESPONSE_CHECKER = "response_checker"
    RESPONSE_FORMATTER = "response_formatter"
    RESPONSE_ROUTER = "response_router"


class ResponseAction(Enum):
    """Possible user actions after receiving a response."""

    CONTINUE = "continue"
    END = "end"
    CLARIFY = "clarify"
    TRANSLATE = "translate"


class HourlyWeather(BaseModel):
    """Hourly weather forecast data."""

    dt: int
    temp: float
    description: str


class DailyWeather(BaseModel):
    """Daily weather forecast data."""

    dt: int
    temp_min: float
    temp_max: float
    description: str


class WeatherResponse(BaseModel):
    """Weather API response with current, hourly, and daily data."""

    location: str
    current_temp: float
    humidity: int
    description: str
    wind_speed: float
    hourly: Optional[List[HourlyWeather]] = None
    daily: Optional[List[DailyWeather]] = None
    success: bool
    error: Optional[str] = None

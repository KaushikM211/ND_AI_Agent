from typing import Dict, Any, List
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import AIMessage, HumanMessage
from nd_conversation_agent.tools import WeatherTool, ND_KB_INSTANCE
from nd_conversation_agent.schemas import AgentResponse
from nd_conversation_agent.settings import settings
import logging

logger = logging.getLogger(__name__)


class NDReActAgent:
    """ReAct agent using LangGraph's built-in create_react_agent"""

    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
            temperature=settings.gemini_temperature,
            max_tokens=500,
        )

        # Initialize tools
        self.weather_tool = WeatherTool()
        self.kb_tool = ND_KB_INSTANCE

        # Create LangGraph agent with MemorySaver
        try:
            self.agent = create_react_agent(
                model=self.llm,
                tools=[
                    self.weather_tool.as_langchain_tool(),
                    self.kb_tool.as_langchain_tool(),
                ],
                checkpointer=MemorySaver(),
            )
        except ImportError:
            # Fallback if MemorySaver not available
            logger.warning(
                "MemorySaver not available, using agent without checkpointer"
            )
            self.agent = create_react_agent(
                model=self.llm,
                tools=[
                    self.weather_tool.as_langchain_tool(),
                    self.kb_tool.as_langchain_tool(),
                ],
            )

    def process_query(self, query: str) -> AgentResponse:
        """Process a user query using LangGraph's React agent"""
        try:
            # Use LangGraph agent
            result = self.agent.invoke({"messages": [HumanMessage(content=query)]})

            # Extract the AI response
            ai_response = "No response generated"
            for msg in reversed(result["messages"]):
                if (
                    hasattr(msg, "content")
                    and msg.content
                    and isinstance(msg, AIMessage)
                ):
                    ai_response = msg.content
                    break

            return AgentResponse(
                response=ai_response,
                source="langgraph_react_agent",
                context={"input": query},
                tools_used=self._extract_tools_used(result),
            )

        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            return AgentResponse(
                response=f"Error: {str(e)}",
                source="error",
                context={"error": str(e)},
                tools_used=[],
            )

    def _extract_tools_used(self, result: Dict[str, Any]) -> List[str]:
        """Extract list of tools used from agent result"""
        return ["langgraph_agent"]


NDREACTAGENT_INSTANCE = NDReActAgent()

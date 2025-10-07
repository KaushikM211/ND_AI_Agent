import logging

# Configure logging FIRST
logging.basicConfig(level=logging.DEBUG, format="%(levelname)s - %(message)s")

# THEN import your other modules
from langgraph.graph import StateGraph, END  # noqa: E402
from nd_conversation_agent.schemas import GraphState  # noqa: E402
from nd_conversation_agent.agent.nd_react_agent import NDREACTAGENT_INSTANCE  # noqa: E402
from nd_conversation_agent.nodes import (  # noqa: E402
    LanguageDetectorNode,
    ReactAgentNode,
    ResponseCheckerNode,
    ResponseFormatterNode,
    ResponseRouterNode,
)
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402


class NDConversationGraph:
    """Main graph builder for the conversation pipeline"""

    def __init__(self):
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        print("🔍 Building graph...")
        workflow = StateGraph(GraphState)

        # Initialize nodes
        print("🔍 Initializing nodes...")
        language_detector = LanguageDetectorNode()
        react_agent = ReactAgentNode(NDREACTAGENT_INSTANCE)
        response_checker = ResponseCheckerNode()
        response_formatter = ResponseFormatterNode()
        response_router = ResponseRouterNode()

        # Add nodes to graph
        print("🔍 Adding nodes to graph...")
        workflow.add_node("language_detector", language_detector)
        workflow.add_node("react_agent", react_agent)
        workflow.add_node("response_checker", response_checker)
        workflow.add_node("response_formatter", response_formatter)
        workflow.add_node("response_router", response_router)

        # Define edges
        print("🔍 Setting edges...")
        workflow.set_entry_point("language_detector")
        workflow.add_edge("language_detector", "react_agent")
        workflow.add_edge("react_agent", "response_checker")
        workflow.add_edge("response_checker", "response_formatter")
        workflow.add_edge("response_formatter", "response_router")
        workflow.add_edge("response_router", END)

        print("🔍 Compiling graph...")
        compiled_graph = workflow.compile()
        print("✅ Graph compiled successfully")
        return compiled_graph

    def process_query(self, user_input: str) -> GraphState:
        """Process a user query through the entire graph"""
        print(f"🚀 STARTING GRAPH with input: '{user_input}'")

        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "metadata": {},
        }

        print("🔍 Initial state validation:")
        print(f"   State type: {type(initial_state)}")
        print(f"   State keys: {list(initial_state.keys())}")
        print(f"   Messages type: {type(initial_state['messages'])}")
        print(f"   Messages length: {len(initial_state['messages'])}")

        for i, msg in enumerate(initial_state["messages"]):
            print(f"   Message {i}: {type(msg)}")
            print(f"     Has content: {hasattr(msg, 'content')}")
            if hasattr(msg, "content"):
                print(f"     Content: '{msg.content}'")
            print(
                f"     Dict: {msg.dict() if hasattr(msg, 'dict') else 'No dict method'}"
            )

        try:
            print("🔍 Step 1: Calling graph.invoke()")

            # Try with different invocation methods
            print("🔍 Attempting direct invoke...")
            result = self.graph.invoke(initial_state)

            print("🔍 Step 2: Graph completed successfully")
            return result

        except Exception as e:
            print("❌ GRAPH ERROR: {e}")
            import traceback

            print("🔍 FULL TRACEBACK:")
            traceback.print_exc()

            # Try alternative invocation
            print("🔍 Trying alternative invocation method...")
            try:
                result = self.graph.invoke(input=initial_state)
                print("✅ Alternative invocation worked!")
                return result
            except Exception as e2:
                print(f"❌ Alternative also failed: {e2}")

            # Return safe state
            return {
                "messages": [
                    HumanMessage(content=user_input),
                    AIMessage(
                        content="Sorry, I encountered an error. Please try again."
                    ),
                ],
                "metadata": {"error": str(e)},
            }


# Global instance
conversation_graph = NDConversationGraph()

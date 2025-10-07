from nd_conversation_agent.agent.nd_react_agent import NDReActAgent
from nd_conversation_agent.schemas import GraphState
from langchain.schema import AIMessage


class ReactAgentNode:
    """Node 2: Process query through ReAct agent"""

    def __init__(self, agent: NDReActAgent):
        self.agent = agent

    def __call__(self, state: GraphState) -> GraphState:
        print("🎯 ENTERING ReactAgentNode")
        print(f"   Input messages count: {len(state.get('messages', []))}")

        for i, msg in enumerate(state.get("messages", [])):
            msg_type = type(msg).__name__
            content = getattr(msg, "content", "NO CONTENT")
            print(f"   Input Message {i}: {msg_type} - '{content}'")

        try:
            # Get English-translated input from metadata
            english_input = state.get("metadata", {}).get("english_input", "")
            print(f"DEBUG: english_input from metadata: '{english_input}'")

            # Fallback: if no english_input, try to get from last message
            if not english_input and state.get("messages"):
                last_message = state["messages"][-1]
                english_input = getattr(last_message, "content", "")
                print(f"DEBUG: english_input from last message: '{english_input}'")

            # Validate we have input to process
            if not english_input:
                print("DEBUG: No valid english_input found")
                state["messages"].append(
                    AIMessage(content="No valid input provided to process.")
                )
                return state

            print(f"DEBUG: Processing query: '{english_input}'")
            # Process through ReAct agent
            result = self.agent.process_query(english_input)
            print(f"DEBUG: Agent result type: {type(result)}")
            print(f"DEBUG: Agent result attributes: {dir(result)}")

            # Update metadata with agent results
            metadata = state.get("metadata", {}).copy()
            metadata.update(
                {
                    "tools_used": getattr(result, "tools_used", []),
                    "source": getattr(result, "source", "agent"),
                }
            )
            state["metadata"] = metadata

            # Append AI response
            response_content = getattr(result, "response", "No response generated.")
            print(f"DEBUG: Response content to append: '{response_content}'")

            # Validate response before appending
            if (
                response_content
                and isinstance(response_content, str)
                and response_content.strip()
            ):
                print(f"🔍 Appending AIMessage: '{response_content}'")
                state["messages"].append(AIMessage(content=response_content))
                print("DEBUG: Successfully appended AI response")
            else:
                print("⚠️ Empty or invalid response, appending fallback message")
                state["messages"].append(AIMessage(content="No response generated."))

        except Exception as e:
            print(f"❌ ERROR in ReactAgentNode: {e}")
            import traceback

            print(f"🔍 FULL TRACEBACK: {traceback.format_exc()}")
            state["messages"].append(AIMessage(content=f"Agent error: {str(e)}"))

        print("✅ EXITING ReactAgentNode")
        print(f"   Output messages count: {len(state.get('messages', []))}")
        for i, msg in enumerate(state.get("messages", [])):
            msg_type = type(msg).__name__
            content = getattr(msg, "content", "NO CONTENT")
            print(f"   Output Message {i}: {msg_type} - '{content}'")

        return state

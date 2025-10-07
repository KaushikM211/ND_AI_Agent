from nd_conversation_agent.schemas import GraphState
from langchain_core.messages import AIMessage


class ResponseRouterNode:
    """Node 5: Determine if the conversation should continue."""

    def __call__(self, state: GraphState) -> GraphState:
        print("🎯 ENTERING ResponseRouterNode")
        print(f"   Input messages count: {len(state.get('messages', []))}")

        for i, msg in enumerate(state.get("messages", [])):
            msg_type = type(msg).__name__
            content = getattr(msg, "content", "NO CONTENT")
            print(f"   Input Message {i}: {msg_type} - '{content}'")

        messages = state.get("messages", [])
        if not messages:
            print("DEBUG: No messages found")
            state["should_continue"] = False
            return state

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage):
            print(f"DEBUG: Last message is not AIMessage, type: {type(last_msg)}")
            state["should_continue"] = False
            return state

        response_text = last_msg.content
        print(f"DEBUG: Response text to analyze: '{response_text}'")

        # Validate response text
        if not response_text or not isinstance(response_text, str):
            print("DEBUG: Invalid response text")
            state["should_continue"] = False
            return state

        # Decide if conversation should continue
        should_continue = self._should_continue_conversation(response_text)
        print(f"DEBUG: Should continue conversation: {should_continue}")

        state["should_continue"] = should_continue

        print("✅ EXITING ResponseRouterNode")
        print(f"   Output messages count: {len(state.get('messages', []))}")
        for i, msg in enumerate(state.get("messages", [])):
            msg_type = type(msg).__name__
            content = getattr(msg, "content", "NO CONTENT")
            print(f"   Output Message {i}: {msg_type} - '{content}'")
        print(f"   should_continue: {should_continue}")

        return state

    def _should_continue_conversation(self, response: str) -> bool:
        """Heuristic to determine if conversation should continue."""
        if not response or not isinstance(response, str):
            print("DEBUG _should_continue_conversation: Invalid response")
            return False

        continue_indicators = [
            "?",
            "please clarify",
            "could you",
            "would you like",
            "anything else",
            "any other questions",
            "let me know",
            "do you need",
            "are you looking for",
            "tell me more",
            "what else",
            "how can i help",
        ]

        response_lower = response.lower().strip()
        print(f"DEBUG _should_continue_conversation: Analyzing: '{response_lower}'")

        # Check for question marks and conversational prompts
        has_question = "?" in response_lower
        has_continuation_phrase = any(
            indicator in response_lower for indicator in continue_indicators
        )

        print(
            f"DEBUG _should_continue_conversation: has_question={has_question}, has_continuation_phrase={has_continuation_phrase}"
        )

        # Log which indicators were found
        if has_continuation_phrase:
            found_indicators = [
                indicator
                for indicator in continue_indicators
                if indicator in response_lower
            ]
            print(
                f"DEBUG _should_continue_conversation: Found indicators: {found_indicators}"
            )

        result = has_question or has_continuation_phrase
        print(f"DEBUG _should_continue_conversation: Final result: {result}")
        return result

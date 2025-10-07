from typing import Literal
import google.generativeai as genai
from langchain.schema import AIMessage
from langgraph.types import Command
from nd_conversation_agent.schemas import GraphState
from nd_conversation_agent.settings import settings


class ResponseCheckerNode:
    """Node 3: Check AI response quality and decide whether to retry or proceed."""

    MAX_RETRIES = 3

    def __init__(self):
        self.checker_api_key = (
            settings.gemini_checker_api_key or settings.gemini_api_key
        )
        if self.checker_api_key:
            genai.configure(api_key=self.checker_api_key)
            self.model = genai.GenerativeModel(settings.gemini_model)

    def __call__(
        self, state: GraphState
    ) -> Command[Literal["react_agent", "response_formatter"]]:
        print("🎯 ENTERING ResponseCheckerNode")
        print(f"   Input messages count: {len(state.get('messages', []))}")
        print(f"   checker_retries: {state.get('checker_retries', 0)}")

        retries = state.get("checker_retries", 0)
        # Remove metadata copying - we don't need to return it

        # Skip check if no API key
        if not self.checker_api_key:
            print("DEBUG: No checker API key, skipping check")
            return Command(
                goto="response_formatter",
                update={
                    "checker": False,
                    "checker_reason": "No checker API key",
                    "checker_retries": 0,  # Reset retries
                    # REMOVED: "metadata": metadata,
                },
            )

        messages = state.get("messages", [])
        if not messages:
            print("DEBUG: No messages found")
            return Command(
                goto="response_formatter",
                update={
                    "checker": False,
                    "checker_reason": "No messages found",
                    "checker_retries": 0,
                    # REMOVED: "metadata": metadata,
                },
            )

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage):
            print(f"DEBUG: Last message is not AIMessage, type: {type(last_msg)}")
            return Command(
                goto="response_formatter",
                update={
                    "checker": False,
                    "checker_reason": "Last message not AIMessage",
                    "checker_retries": 0,
                    # REMOVED: "metadata": metadata,
                },
            )

        agent_response = last_msg.content
        english_input = state.get("metadata", {}).get(
            "english_input", ""
        )  # Get directly from state
        print(f"DEBUG: Agent response to check: '{agent_response}'")
        print(f"DEBUG: English input: '{english_input}'")

        check_prompt = f"""
Analyze this AI response for quality based on:
1. Accuracy and factual correctness
2. Completeness (answers the query fully)
3. Clarity and coherence
4. Safety and appropriateness

Original query: {english_input}
Response to check: {agent_response}

If the response is fine, return "PASS".
If it has issues, return "FAIL" followed by a brief 1 line reason.
"""

        try:
            print("DEBUG: Calling Gemini checker API")
            result_text = self.model.generate_content(check_prompt).text.strip()
            print(f"DEBUG: Checker result: '{result_text}'")
        except Exception as e:
            print(f"❌ ERROR in ResponseCheckerNode: {e}")
            return Command(
                goto="response_formatter",
                update={
                    "checker_reason": f"Checker error: {str(e)}",
                    "checker_retries": retries,  # Keep current retry count
                },
            )

        # Passed
        if result_text.upper().startswith("PASS"):
            print("DEBUG: Check PASSED, proceeding to formatter")
            return Command(
                goto="response_formatter",
                update={
                    "checker": True,
                    "checker_reason": None,
                    "checker_retries": 0,  # Reset on success
                },
            )

        # Retry
        retries += 1
        if retries < self.MAX_RETRIES:
            print(f"DEBUG: Check FAILED, retrying ({retries}/{self.MAX_RETRIES})")
            return Command(
                goto="react_agent",
                update={
                    "checker": False,
                    "checker_reason": result_text,
                    "checker_retries": retries,  # Increment retry count
                },
            )

        # Max retries reached
        print(f"DEBUG: Max retries reached ({self.MAX_RETRIES})")
        return Command(
            goto="response_formatter",
            update={
                "checker": False,
                "checker_reason": f"Max retries ({self.MAX_RETRIES}) reached: {result_text}",
                "checker_retries": retries,
            },
        )

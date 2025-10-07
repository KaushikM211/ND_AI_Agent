import requests
import re
from nd_conversation_agent.schemas import GraphState
from nd_conversation_agent.settings import settings
from langchain_core.messages import AIMessage


class ResponseFormatterNode:
    """Node 4: Format the last AI response and translate back to original language."""

    def __init__(self):
        self.hf_api_token = settings.hf_api_token

    def __call__(self, state: GraphState) -> GraphState:
        print("🎯 ENTERING ResponseFormatterNode")
        print(f"   Input messages count: {len(state.get('messages', []))}")

        for i, msg in enumerate(state.get("messages", [])):
            msg_type = type(msg).__name__
            content = getattr(msg, "content", "NO CONTENT")
            print(f"   Input Message {i}: {msg_type} - '{content}'")

        messages = state.get("messages", [])
        if not messages:
            print("DEBUG: No messages to format")
            return state  # nothing to format

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage):
            print(f"DEBUG: Last message is not AIMessage, type: {type(last_msg)}")
            return state

        response_text = last_msg.content
        print(f"DEBUG: Original response text: '{response_text}'")

        # Validate response text
        if not response_text or not isinstance(response_text, str):
            print("DEBUG: Invalid response text")
            return state

        # Format response
        formatted_text = self._format_response(response_text)
        print(f"DEBUG: Formatted text: '{formatted_text}'")

        # Translate back if needed
        target_lang = state.get("metadata", {}).get("detected_language", "en")
        print(f"DEBUG: Target language: {target_lang}")

        if target_lang != "en" and self.hf_api_token and formatted_text.strip():
            print(f"DEBUG: Translating back to {target_lang}")
            translated_text = self._translate_to_language(formatted_text, target_lang)
            # Only update if translation succeeded and is different
            if translated_text and translated_text != formatted_text:
                formatted_text = translated_text
                print(f"DEBUG: Translated text: '{formatted_text}'")
            else:
                print("DEBUG: Translation not needed or failed")
        else:
            print(
                f"DEBUG: No translation needed (target_lang: {target_lang}, has_token: {bool(self.hf_api_token)})"
            )

        # Update the last message in place
        print(f"🔍 Updating last message content to: '{formatted_text}'")
        last_msg.content = formatted_text

        print("✅ EXITING ResponseFormatterNode")
        print(f"   Output messages count: {len(state.get('messages', []))}")
        for i, msg in enumerate(state.get("messages", [])):
            msg_type = type(msg).__name__
            content = getattr(msg, "content", "NO CONTENT")
            print(f"   Output Message {i}: {msg_type} - '{content}'")

        return state

    def _format_response(self, text: str) -> str:
        """Trim, clean, and truncate long responses."""
        if not text:
            print("DEBUG _format_response: Empty input text")
            return ""

        print(f"DEBUG _format_response: Input length: {len(text)}")
        # Clean up excessive whitespace
        text = re.sub(r"\n\s*\n", "\n\n", text)
        text = text.strip()

        # Truncate if too long
        max_length = 2000
        safe_length = 1500

        if len(text) > max_length:
            print(
                f"DEBUG _format_response: Truncating from {len(text)} to ~{safe_length}"
            )
            sentences = text.split(".")
            truncated = []
            total_length = 0

            for sentence in sentences:
                sentence = sentence.strip()
                if sentence:  # Skip empty sentences
                    if total_length + len(sentence) < safe_length:
                        truncated.append(sentence)
                        total_length += len(sentence)
                    else:
                        break

            if truncated:
                text = ". ".join(truncated).rstrip() + "..."
            else:
                # Fallback: simple truncation
                text = text[:safe_length].rstrip() + "..."

        print(f"DEBUG _format_response: Output length: {len(text)}")
        return text

    def _translate_to_language(self, text: str, target_lang: str) -> str:
        """Translate text to target language using Hugging Face API."""
        if target_lang == "en" or not text.strip():
            print("DEBUG _translate_to_language: No translation needed")
            return text

        API_URL = f"https://api-inference.huggingface.co/models/Helsinki-NLP/opus-mt-en-{target_lang}"
        headers = {"Authorization": f"Bearer {self.hf_api_token}"}
        print(f"DEBUG _translate_to_language: Calling API for {target_lang}")

        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json={"inputs": text},
                timeout=30,  # Increased timeout
            )

            if response.status_code == 503:
                print("DEBUG _translate_to_language: Model loading (503)")
                return text  # Model loading

            response.raise_for_status()
            result = response.json()
            print(f"DEBUG _translate_to_language: API response: {result}")

            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], dict) and "translation_text" in result[0]:
                    return result[0]["translation_text"]
                elif isinstance(result[0], str):
                    return result[0]

            print("DEBUG _translate_to_language: Unexpected response format")
            return text

        except requests.exceptions.RequestException as e:
            print(f"❌ ERROR in _translate_to_language: RequestException: {e}")
            return text
        except Exception as e:
            print(f"❌ ERROR in _translate_to_language: Exception: {e}")
            return text

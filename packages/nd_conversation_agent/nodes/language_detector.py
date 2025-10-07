from langdetect import detect, LangDetectException
import requests
from nd_conversation_agent.schemas import GraphState
from nd_conversation_agent.settings import settings
from langchain.schema import HumanMessage


class LanguageDetectorNode:
    """Node 1: Detect input language and store English translation if needed."""

    def __init__(self):
        self.hf_api_token = settings.hf_api_token

    def __call__(self, state: GraphState) -> GraphState:
        print("🎯 ENTERING LanguageDetectorNode")
        print(f"   Input messages count: {len(state.get('messages', []))}")

        for i, msg in enumerate(state.get("messages", [])):
            msg_type = type(msg).__name__
            content = getattr(msg, "content", "NO CONTENT")
            print(f"   Input Message {i}: {msg_type} - '{content}'")

        try:
            # Ensure messages list exists
            if "messages" not in state:
                state["messages"] = []

            if not state["messages"]:
                print("DEBUG: No messages to detect language")
                # Store error in metadata instead of creating new field
                if "metadata" not in state:
                    state["metadata"] = {}
                state["metadata"]["language_detection_error"] = (
                    "No messages to detect language."
                )
                return state

            last_message = state["messages"][-1]
            user_text = getattr(last_message, "content", "")
            print(f"DEBUG: Last message content: '{user_text}'")

            # Validate user text
            if not user_text or not isinstance(user_text, str):
                print("DEBUG: No valid text content")
                if "metadata" not in state:
                    state["metadata"] = {}
                state["metadata"]["language_detection_error"] = (
                    "No valid text content to detect language."
                )
                return state

            # Detect language
            try:
                detected_lang = detect(user_text)
                print(f"DEBUG: Detected language: {detected_lang}")
            except LangDetectException:
                detected_lang = "en"
                print(f"DEBUG: LangDetectException, defaulting to: {detected_lang}")

            # Translate to English if needed
            english_text = user_text
            if detected_lang != "en" and self.hf_api_token and user_text.strip():
                print(f"DEBUG: Attempting translation from {detected_lang} to en")
                translated_text = self._translate_to_english(user_text)
                print(f"DEBUG: Translation result: '{translated_text}'")

                # Only append translation if different and valid
                if (
                    translated_text
                    and translated_text != user_text
                    and isinstance(translated_text, str)
                ):
                    english_text = translated_text
                    # Validate before appending
                    if english_text.strip():
                        print(f"🔍 Appending HumanMessage: '{english_text}'")
                        state["messages"].append(HumanMessage(content=english_text))
                    else:
                        print("⚠️ Skipping empty translation")
                else:
                    print("DEBUG: Translation not needed or invalid")
            else:
                print(
                    f"DEBUG: No translation needed (lang: {detected_lang}, has_token: {bool(self.hf_api_token)})"
                )

            # Initialize metadata if not exists
            if "metadata" not in state:
                state["metadata"] = {}

            # Store metadata safely
            state["metadata"]["detected_language"] = detected_lang
            state["metadata"]["english_input"] = english_text

            # Clear any previous error from metadata
            if "language_detection_error" in state["metadata"]:
                del state["metadata"]["language_detection_error"]

        except Exception as e:
            print(f"❌ ERROR in LanguageDetectorNode: {e}")
            # Store error in metadata instead of creating new field
            if "metadata" not in state:
                state["metadata"] = {}
            state["metadata"]["language_detection_error"] = (
                f"Language detection failed: {str(e)}"
            )

        print("✅ EXITING LanguageDetectorNode")
        print(f"   Output messages count: {len(state.get('messages', []))}")
        for i, msg in enumerate(state.get("messages", [])):
            msg_type = type(msg).__name__
            content = getattr(msg, "content", "NO CONTENT")
            print(f"   Output Message {i}: {msg_type} - '{content}'")

        return state

    def _translate_to_english(self, text: str) -> str:
        """Translate text to English using Hugging Face API."""
        API_URL = (
            "https://api-inference.huggingface.co/models/Helsinki-NLP/opus-mt-mul-en"
        )
        headers = {"Authorization": f"Bearer {self.hf_api_token}"}

        try:
            print(f"DEBUG: Calling translation API with text: '{text}'")
            response = requests.post(
                API_URL,
                headers=headers,
                json={"inputs": text},
                timeout=30,
            )

            if response.status_code == 503:
                print("DEBUG: Translation API - Model loading (503)")
                return text

            response.raise_for_status()
            result = response.json()
            print(f"DEBUG: Translation API response: {result}")

            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], dict) and "translation_text" in result[0]:
                    return result[0]["translation_text"]
                elif isinstance(result[0], str):
                    return result[0]

            return text

        except requests.exceptions.RequestException as e:
            print(f"DEBUG: Translation API RequestException: {e}")
            return text
        except Exception as e:
            print(f"DEBUG: Translation API Exception: {e}")
            return text

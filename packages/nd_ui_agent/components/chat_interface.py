import streamlit as st
from typing import Dict, Any


class ChatInterface:
    """Main chat interface component"""

    def __init__(self):
        self.initialize_conversation_history()

    def initialize_conversation_history(self):
        """Initialize conversation history in session state"""
        if "conversation_history" not in st.session_state:
            st.session_state.conversation_history = []

    def add_message(self, role: str, text: str, lang: str = "en"):
        """Add a message to conversation history"""
        # Prevent duplicates by checking last message
        last_msg = (
            st.session_state.conversation_history[-1]
            if st.session_state.conversation_history
            else None
        )

        # Check if this is a duplicate of the last message
        if last_msg and last_msg[1] == text and last_msg[0] == role:
            return  # Skip duplicate

        # Add new message as tuple (role, message, language)
        st.session_state.conversation_history.append((role, text, lang))

    def render_chat_messages(self):
        """Render the chat message history"""
        st.markdown("### 💬 Conversation")

        # Check if we have any messages
        if not st.session_state.conversation_history:
            st.info("💡 Start a conversation by typing a message below!")
            return

        for role, message, lang in st.session_state.conversation_history:
            if role == "user":
                self._render_user_message(message, lang)
            else:
                self._render_assistant_message(message, lang)

    def _render_user_message(self, message: str, lang: str):
        """Render a user message bubble"""
        with st.chat_message("user"):
            st.markdown(f"**You:** {message}")
            if lang and lang != "en":
                st.caption(f"🌐 Original language: {lang.upper()}")

    def _render_assistant_message(self, message: str, lang: str):
        """Render an assistant message bubble"""
        with st.chat_message("assistant"):
            st.markdown(message)

            # Show language info if translated
            if lang and lang != "en":
                st.caption(f"🌐 Translated to {lang.upper()}")

            # Show metadata if available
            if hasattr(st.session_state, "last_response_state"):
                metadata = st.session_state.last_response_state.get("metadata", {})
                if metadata.get("tools_used"):
                    tools = ", ".join(metadata["tools_used"])
                    st.caption(f"🛠️ Used: {tools}")

    def render_response_metrics(self, state: Dict[str, Any]):
        """Display response metrics and processing information"""
        metadata = state.get("metadata", {})

        if metadata or state.get("detected_language"):
            with st.expander("📊 Response Details"):
                cols = st.columns(3)

                with cols[0]:
                    detected_lang = metadata.get("detected_language", "en")
                    st.metric("Detected Language", detected_lang.upper())

                with cols[1]:
                    tools_used = metadata.get("tools_used", [])
                    st.metric("Tools Used", len(tools_used))

                with cols[2]:
                    # Get the last AI message length
                    messages = state.get("messages", [])
                    ai_response = ""
                    for msg in reversed(messages):
                        if hasattr(msg, "content") and msg.content:
                            ai_response = msg.content
                            break
                    st.metric("Response Length", f"{len(ai_response)} chars")

                # Show processing steps
                st.caption("**Processing Pipeline:**")
                steps = []
                if metadata.get("detected_language"):
                    steps.append("✓ Language Detection")
                if metadata.get("english_input"):
                    steps.append("✓ Translation")
                if metadata.get("tools_used"):
                    steps.append("✓ AI Processing")
                if metadata.get("source"):
                    steps.append("✓ Quality Check")

                if steps:
                    st.info(" → ".join(steps))
                else:
                    st.info("Basic processing completed")

    def clear_conversation(self):
        """Clear the conversation history"""
        st.session_state.conversation_history = []
        if hasattr(st.session_state, "last_response_state"):
            st.session_state.last_response_state = None

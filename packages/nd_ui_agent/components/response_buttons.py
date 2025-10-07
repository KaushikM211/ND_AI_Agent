import streamlit as st
from typing import Callable, Optional


class ResponseButtons:
    """Component for response action buttons (Continue, End, Clarify, Translate)"""

    def __init__(self):
        self.actions = {
            "continue": {"label": "➡️ Continue", "help": "Ask a follow-up question"},
            "end": {"label": "✅ End", "help": "End this conversation"},
            "clarify": {"label": "❓ Clarify", "help": "Ask for clarification"},
            "translate": {
                "label": "🌐 Translate",
                "help": "Show in different language",
            },
        }

    def render(self, on_action: Callable) -> Optional[str]:
        """Render response buttons and return selected action"""
        st.markdown("---")
        st.subheader("What would you like to do next?")

        col1, col2, col3, col4 = st.columns(4)

        selected_action = None

        with col1:
            if st.button(
                self.actions["continue"]["label"],
                help=self.actions["continue"]["help"],
                use_container_width=True,
                key="btn_continue",  # Unique key
            ):
                selected_action = "continue"

        with col2:
            if st.button(
                self.actions["end"]["label"],
                help=self.actions["end"]["help"],
                use_container_width=True,
                key="btn_end",  # Unique key
            ):
                selected_action = "end"

        with col3:
            if st.button(
                self.actions["clarify"]["label"],
                help=self.actions["clarify"]["help"],
                use_container_width=True,
                key="btn_clarify",  # Unique key
            ):
                selected_action = "clarify"

        with col4:
            if st.button(
                self.actions["translate"]["label"],
                help=self.actions["translate"]["help"],
                use_container_width=True,
                key="btn_translate",  # Unique key
            ):
                selected_action = "translate"

        if selected_action:
            on_action(selected_action)
            return selected_action

        return None

    def get_clarification_prompt(self) -> Optional[str]:
        """Get clarification prompt based on user input"""
        clarification = st.text_input(
            "What would you like me to clarify?",
            placeholder="Could you explain this differently?",
            key="clarification_input",
        )

        # Only return if user actually entered something
        return clarification if clarification and clarification.strip() else None

    def get_translation_language(self) -> str:
        """Get target language for translation"""
        languages = {
            "en": "English",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "it": "Italian",
            "pt": "Portuguese",
            "ja": "Japanese",
            "ko": "Korean",
            "zh": "Chinese",
            "hi": "Hindi",
        }

        selected_lang = st.selectbox(
            "Translate to:",
            options=list(languages.keys()),
            format_func=lambda x: languages[x],
            key="translation_lang",
        )

        return selected_lang

    def render_minimal(self, on_action: Callable) -> Optional[str]:
        """Render a minimal version of buttons (for compact spaces)"""
        st.markdown("**Next steps:**")

        col1, col2 = st.columns(2)
        selected_action = None

        with col1:
            if st.button("➡️ Continue", key="min_continue"):
                selected_action = "continue"
            if st.button("❓ Clarify", key="min_clarify"):
                selected_action = "clarify"

        with col2:
            if st.button("✅ End", key="min_end"):
                selected_action = "end"
            if st.button("🌐 Translate", key="min_translate"):
                selected_action = "translate"

        if selected_action:
            on_action(selected_action)

        return selected_action

import streamlit as st


class LanguageSelector:
    """Component for language selection and detection display"""

    def __init__(self):
        self.supported_languages = {
            "auto": "🌐 Auto Detect",
            "en": "🇺🇸 English",
            "es": "🇪🇸 Spanish",
            "fr": "🇫🇷 French",
            "de": "🇩🇪 German",
            "it": "🇮🇹 Italian",
            "pt": "🇵🇹 Portuguese",
            "ja": "🇯🇵 Japanese",
            "ko": "🇰🇷 Korean",
            "zh": "🇨🇳 Chinese",
            "hi": "🇮🇳 Hindi",
        }

    def render_selector(self) -> str:
        """Render language selector and return selected language code"""
        st.sidebar.markdown("### 🌐 Language Settings")

        selected_lang = st.sidebar.selectbox(
            "Preferred Language:",
            options=list(self.supported_languages.keys()),
            format_func=lambda x: self.supported_languages[x],
            index=0,  # Auto-detect by default
            key="language_selector",
        )

        # Show help text
        st.sidebar.caption("Auto-detect will identify and translate if needed")

        return selected_lang

    def display_detected_language(self, detected_lang: str, original_lang: str = None):
        """Display detected language information"""
        # Validate inputs
        if not detected_lang or detected_lang == "auto":
            return

        # Get display name with fallback
        lang_name = self.supported_languages.get(detected_lang, detected_lang.upper())

        # Show detection result
        st.sidebar.success(f"**Detected Language:** {lang_name}")

        # Show translation info if applicable
        if (
            original_lang
            and original_lang != detected_lang
            and original_lang != "auto"
            and original_lang in self.supported_languages
        ):
            original_name = self.supported_languages.get(
                original_lang, original_lang.upper()
            )
            st.sidebar.info(f"**Translated from:** {original_name}")

    def get_language_name(self, lang_code: str) -> str:
        """Get display name for language code with fallback"""
        return self.supported_languages.get(lang_code, lang_code.upper())

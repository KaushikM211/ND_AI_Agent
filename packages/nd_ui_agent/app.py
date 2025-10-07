import streamlit as st
import tempfile
import os
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG, format="%(levelname)s - %(message)s")

# Import our components
from nd_ui_agent.components import ChatInterface, ResponseButtons, LanguageSelector  # noqa: E402

# Import our graph
from nd_conversation_agent.main import conversation_graph  # noqa: E402
from nd_knowledge_base.retriever import KnowledgeRetriever, QDRANT_CLIENT  # noqa: E402

# Page configuration
st.set_page_config(
    page_title="NeuraDynamics AI Assistant",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .subheader {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-container {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        background-color: #fafafa;
    }
    .stButton button {
        width: 100%;
    }
</style>
""",
    unsafe_allow_html=True,
)


class NeuraDynamicsApp:
    """Main application class"""

    def __init__(self):
        self.chat_interface = ChatInterface()
        self.response_buttons = ResponseButtons()
        self.language_selector = LanguageSelector()
        self.retriever = KnowledgeRetriever(QDRANT_CLIENT)
        self.retriever.load_vector_store()

    def initialize_session_state(self):
        """Initialize session state variables"""
        if "conversation_history" not in st.session_state:
            st.session_state.conversation_history = []
        if "last_response_state" not in st.session_state:
            st.session_state.last_response_state = None
        if "waiting_for_clarification" not in st.session_state:
            st.session_state.waiting_for_clarification = False
        if "waiting_for_translation" not in st.session_state:
            st.session_state.waiting_for_translation = False
        if "knowledge_retriever" not in st.session_state:
            st.session_state.knowledge_retriever = KnowledgeRetriever(QDRANT_CLIENT)

    def render_sidebar(self):
        """Render the sidebar with configuration options"""
        st.sidebar.title("⚙️ Configuration")

        # Language selection
        selected_lang = self.language_selector.render_selector()

        # PDF upload for knowledge base
        st.sidebar.markdown("---")
        st.sidebar.subheader("📚 Knowledge Base")
        uploaded_file = st.sidebar.file_uploader(
            "Upload PDF",
            type=["pdf"],
            help="Upload a PDF file to process and chat with",
        )

        # Process uploaded file
        retriever = st.session_state.knowledge_retriever

        if uploaded_file is not None:
            try:
                # Create temp file
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=".pdf"
                ) as tmp_file:
                    uploaded_file.seek(0)
                    tmp_file.write(uploaded_file.read())
                    tmp_path = tmp_file.name

                # Process PDF using the single retriever instance
                with st.spinner("Processing PDF... This may take a moment."):
                    # Check if retriever already has this collection loaded
                    if not retriever.vector_store:
                        chunks = retriever.load_and_process_pdf(tmp_path)
                    else:
                        # If retriever already initialized, just add docs to it
                        chunks = retriever.add_documents_from_pdf(tmp_path)

                    st.sidebar.success(
                        f"PDF processed successfully! Created {len(chunks)} chunks."
                    )

            except Exception as e:
                st.sidebar.error(f"Error processing PDF: {str(e)}")

            finally:
                if "tmp_path" in locals() and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        # Conversation controls
        st.sidebar.markdown("---")
        st.sidebar.subheader("💬 Conversation")
        if st.sidebar.button("🔄 Clear Conversation", use_container_width=True):
            self.chat_interface.clear_conversation()
            st.rerun()

        return selected_lang

    def handle_user_input(self, user_input: str, preferred_lang: str):
        """Process user input through the graph pipeline"""
        try:
            with st.spinner("🌐 Processing your query..."):
                # DEBUG: Log the start
                logging.info(f"🎯 Starting graph processing for: '{user_input}'")

                # Process through graph pipeline
                result_state = conversation_graph.process_query(user_input)

                # DEBUG: Log the result
                logging.info("✅ Graph processing completed")
                logging.info(f"📊 Result keys: {list(result_state.keys())}")

                messages = result_state.get("messages", [])
                logging.info(f"📝 Number of messages: {len(messages)}")

                for i, msg in enumerate(messages):
                    content = getattr(msg, "content", "NO CONTENT")
                    logging.info(f"📝 Message {i}: '{content}'")

                # Store for later use
                st.session_state.last_response_state = result_state

                # Extract the actual AI response from messages
                ai_response = "No response generated"

                # Find the last AI message
                for msg in reversed(messages):
                    if hasattr(msg, "content") and msg.content and msg.content.strip():
                        ai_response = msg.content
                        break

                # Get detected language from metadata
                detected_lang = result_state.get("metadata", {}).get(
                    "detected_language", "en"
                )

                # Add to conversation history
                self.chat_interface.add_message("user", user_input, detected_lang)
                self.chat_interface.add_message("assistant", ai_response, detected_lang)

                # Display metrics if available
                self.chat_interface.render_response_metrics(result_state)

                return result_state

        except Exception as e:
            logging.error(f"❌ Error processing query: {str(e)}")
            st.error(f"Error processing query: {str(e)}")
            return None

    def handle_response_action(self, action: str):
        """Handle user action after response"""
        if action == "continue":
            st.session_state.waiting_for_clarification = False
            st.session_state.waiting_for_translation = False
            st.rerun()

        elif action == "end":
            st.success("Conversation ended. Ready for a new query!")
            st.session_state.conversation_history = []
            st.session_state.last_response_state = None
            st.session_state.waiting_for_clarification = False
            st.session_state.waiting_for_translation = False
            st.rerun()

        elif action == "clarify":
            st.session_state.waiting_for_clarification = True
            st.rerun()

        elif action == "translate":
            st.session_state.waiting_for_translation = True
            st.rerun()

    def render_clarification_interface(self):
        """Render interface for clarification"""
        st.info("💡 What would you like me to clarify?")
        clarification = self.response_buttons.get_clarification_prompt()

        if clarification:
            # Process clarification as a new query
            self.handle_user_input(f"Clarify this: {clarification}", "en")
            st.session_state.waiting_for_clarification = False
            st.rerun()

    def render_translation_interface(self):
        """Render interface for translation"""
        st.info("🌐 Select target language for translation:")
        target_lang = self.response_buttons.get_translation_language()

        if target_lang and st.button("Translate Response"):
            if st.session_state.last_response_state:
                st.warning(
                    "Translation feature will be implemented in the next version"
                )
            st.session_state.waiting_for_translation = False
            st.rerun()

    def render_main_interface(self):
        """Render the main chat interface"""
        st.title("🌐 NeuraDynamics AI Assistant")
        st.markdown("### Multilingual AI with RAG & Weather Capabilities")

        # Render chat messages
        self.chat_interface.render_chat_messages()

        # User input
        user_input = st.chat_input("Ask me about weather or query documents...")

        if user_input:
            preferred_lang = st.session_state.get("preferred_language", "auto")
            result_state = self.handle_user_input(user_input, preferred_lang)

            if result_state:
                # Show response buttons
                self.response_buttons.render(self.handle_response_action)

    def run(self):
        """Main application runner"""
        self.initialize_session_state()

        # Render sidebar
        preferred_lang = self.render_sidebar()
        st.session_state.preferred_language = preferred_lang

        # Show detected language if available
        if st.session_state.last_response_state:
            metadata = st.session_state.last_response_state.get("metadata", {})
            detected_lang = metadata.get("detected_language")
            if detected_lang:
                self.language_selector.display_detected_language(
                    detected_lang, detected_lang
                )

        # Render appropriate interface based on state
        if st.session_state.waiting_for_clarification:
            self.render_clarification_interface()
        elif st.session_state.waiting_for_translation:
            self.render_translation_interface()
        else:
            self.render_main_interface()


# Run the application
if __name__ == "__main__":
    app = NeuraDynamicsApp()
    app.run()

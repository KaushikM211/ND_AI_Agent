import pytest
from unittest.mock import patch, MagicMock
from langchain.schema import HumanMessage
from nd_conversation_agent.nodes import LanguageDetectorNode
from nd_conversation_agent.schemas import GraphState


class TestLanguageDetectorNode:
    @pytest.fixture
    def node(self):
        return LanguageDetectorNode()

    def test_initialization(self, node):
        assert node is not None
        assert hasattr(node, "hf_api_token")

    @patch("nd_conversation_agent.nodes.language_detector.detect")
    def test_english_detection_no_translation_needed(self, mock_detect, node):
        mock_detect.return_value = "en"
        state = GraphState(
            messages=[HumanMessage(content="What's the weather in London?")]
        )

        result = node(state)

        assert result["metadata"]["detected_language"] == "en"
        assert result["metadata"]["english_input"] == "What's the weather in London?"
        assert "language_detection_error" not in result["metadata"]
        # Should not add additional messages for English input
        assert len(result["messages"]) == 1

    @patch("nd_conversation_agent.nodes.language_detector.detect")
    def test_spanish_detection_without_translation_api(self, mock_detect, node):
        mock_detect.return_value = "es"
        # Mock no API token to test fallback behavior
        node.hf_api_token = None
        state = GraphState(
            messages=[HumanMessage(content="¿Qué tiempo hace en Londres?")]
        )

        result = node(state)

        assert result["metadata"]["detected_language"] == "es"
        assert result["metadata"]["english_input"] == "¿Qué tiempo hace en Londres?"
        assert "language_detection_error" not in result["metadata"]
        # Should not add additional messages when no translation occurs
        assert len(result["messages"]) == 1

    @patch("nd_conversation_agent.nodes.language_detector.requests.post")
    @patch("nd_conversation_agent.nodes.language_detector.detect")
    def test_spanish_detection_with_translation(self, mock_detect, mock_post, node):
        mock_detect.return_value = "es"
        # Mock successful translation response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {"translation_text": "What's the weather in London?"}
        ]
        mock_post.return_value = mock_response

        state = GraphState(
            messages=[HumanMessage(content="¿Qué tiempo hace en Londres?")]
        )

        result = node(state)

        assert result["metadata"]["detected_language"] == "es"
        assert result["metadata"]["english_input"] == "What's the weather in London?"
        assert "language_detection_error" not in result["metadata"]
        # Should add translated message to messages list
        assert len(result["messages"]) == 2
        assert result["messages"][1].content == "What's the weather in London?"

    def test_empty_messages_list(self, node):
        state = GraphState(messages=[])

        result = node(state)

        assert "metadata" in result
        assert "language_detection_error" in result["metadata"]
        assert (
            "No messages to detect language"
            in result["metadata"]["language_detection_error"]
        )

    def test_no_messages_key_in_state(self, node):
        state = GraphState()  # No messages key

        result = node(state)

        assert "messages" in result
        assert "metadata" in result
        assert "language_detection_error" in result["metadata"]

    def test_invalid_message_content(self, node):
        state = GraphState(messages=[HumanMessage(content="")])

        result = node(state)

        assert "metadata" in result
        assert "language_detection_error" in result["metadata"]
        assert "No valid text content" in result["metadata"]["language_detection_error"]

    @patch("nd_conversation_agent.nodes.language_detector.requests.post")
    @patch("nd_conversation_agent.nodes.language_detector.detect")
    def test_translation_api_failure(self, mock_detect, mock_post, node):
        mock_detect.return_value = "es"
        mock_post.side_effect = Exception("API failure")
        state = GraphState(messages=[HumanMessage(content="Test spanish input")])

        result = node(state)

        # Should fall back to original text on API failure
        assert result["metadata"]["detected_language"] == "es"
        assert result["metadata"]["english_input"] == "Test spanish input"
        assert "language_detection_error" not in result["metadata"]
        # Should not add additional messages on API failure
        assert len(result["messages"]) == 1

    @patch("nd_conversation_agent.nodes.language_detector.requests.post")
    @patch("nd_conversation_agent.nodes.language_detector.detect")
    def test_translation_api_503_service_unavailable(
        self, mock_detect, mock_post, node
    ):
        mock_detect.return_value = "es"
        mock_response = MagicMock()
        mock_response.status_code = 503  # Service unavailable
        mock_post.return_value = mock_response

        state = GraphState(messages=[HumanMessage(content="Test spanish input")])

        result = node(state)

        # Should fall back to original text on 503
        assert result["metadata"]["detected_language"] == "es"
        assert result["metadata"]["english_input"] == "Test spanish input"
        assert "language_detection_error" not in result["metadata"]
        assert len(result["messages"]) == 1

    @patch("nd_conversation_agent.nodes.language_detector.requests.post")
    @patch("nd_conversation_agent.nodes.language_detector.detect")
    def test_empty_translation_result(self, mock_detect, mock_post, node):
        mock_detect.return_value = "es"
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = []  # Empty response
        mock_post.return_value = mock_response

        state = GraphState(messages=[HumanMessage(content="Test spanish input")])

        result = node(state)

        # Should fall back to original text on empty translation
        assert result["metadata"]["detected_language"] == "es"
        assert result["metadata"]["english_input"] == "Test spanish input"
        assert "language_detection_error" not in result["metadata"]
        assert len(result["messages"]) == 1

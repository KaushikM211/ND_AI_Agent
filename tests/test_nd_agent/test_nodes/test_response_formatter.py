import pytest
from unittest.mock import Mock, patch
from nd_conversation_agent.nodes import ResponseFormatterNode
from nd_conversation_agent.schemas import GraphState
from langchain.schema import AIMessage, HumanMessage


class TestResponseFormatterNode:
    @pytest.fixture
    def node(self):
        return ResponseFormatterNode()

    def test_english_response_no_translation_needed(self, node):
        """Test formatting English response without translation"""
        state = GraphState(
            messages=[AIMessage(content="This is a test response.")],
            metadata={"detected_language": "en"},
        )

        result = node(state)

        # Should format but not translate
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == "This is a test response."
        # Message should be updated in place (same object)
        assert result["messages"][0] is state["messages"][0]

    @patch("nd_conversation_agent.nodes.response_formatter.requests.post")
    def test_translation_to_spanish_successful(self, mock_post, node):
        """Test successful translation back to Spanish"""
        # Mock translation response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {"translation_text": "Esta es una respuesta de prueba."}
        ]
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        node.hf_api_token = "test_token"
        state = GraphState(
            messages=[AIMessage(content="This is a test response.")],
            metadata={"detected_language": "es"},
        )

        result = node(state)

        # Should translate and update message content
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == "Esta es una respuesta de prueba."
        mock_post.assert_called_once()

    def test_response_formatting_truncation(self, node):
        """Test that long responses are properly truncated"""
        long_response = "This is a very long response. " * 100  # ~2600 chars
        state = GraphState(
            messages=[AIMessage(content=long_response)],
            metadata={"detected_language": "en"},
        )

        result = node(state)

        # Should be truncated to around 1500 chars + "..."
        formatted_response = result["messages"][0].content
        assert len(formatted_response) < len(long_response)
        assert "..." in formatted_response
        assert len(formatted_response) <= 2000  # Max length

    def test_empty_messages_list(self, node):
        """Test behavior with empty messages list"""
        state = GraphState(messages=[])

        result = node(state)

        # Should return state unchanged
        assert result == state
        assert len(result["messages"]) == 0

    def test_last_message_not_ai_message(self, node):
        """Test behavior when last message is not AIMessage"""
        state = GraphState(
            messages=[HumanMessage(content="User message")],
            metadata={"detected_language": "en"},
        )

        result = node(state)

        # Should return state unchanged
        assert result == state
        assert result["messages"][0].content == "User message"

    def test_empty_response_text(self, node):
        """Test behavior with empty response content"""
        state = GraphState(
            messages=[AIMessage(content="")], metadata={"detected_language": "en"}
        )

        result = node(state)

        # Should handle empty content gracefully
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == ""

    @patch("nd_conversation_agent.nodes.response_formatter.requests.post")
    def test_translation_api_failure(self, mock_post, node):
        """Test behavior when translation API fails"""
        mock_post.side_effect = Exception("API timeout")

        node.hf_api_token = "test_token"
        original_content = "This is a test response."
        state = GraphState(
            messages=[AIMessage(content=original_content)],
            metadata={"detected_language": "es"},
        )

        result = node(state)

        # Should fall back to original formatted content
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == original_content

    @patch("nd_conversation_agent.nodes.response_formatter.requests.post")
    def test_translation_api_503_service_unavailable(self, mock_post, node):
        """Test behavior when translation API returns 503"""
        mock_response = Mock()
        mock_response.status_code = 503  # Service unavailable
        mock_post.return_value = mock_response

        node.hf_api_token = "test_token"
        original_content = "This is a test response."
        state = GraphState(
            messages=[AIMessage(content=original_content)],
            metadata={"detected_language": "es"},
        )

        result = node(state)

        # Should fall back to original content on 503
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == original_content

    def test_no_hf_api_token_skips_translation(self, node):
        """Test that translation is skipped when no API token"""
        node.hf_api_token = None  # No API token

        original_content = "This is a test response."
        state = GraphState(
            messages=[AIMessage(content=original_content)],
            metadata={"detected_language": "es"},  # Spanish but no token
        )

        result = node(state)

        # Should not translate due to missing token
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == original_content

    def test_no_detected_language_in_metadata(self, node):
        """Test behavior when detected_language is not in metadata"""
        state = GraphState(
            messages=[AIMessage(content="Test response")],
            metadata={},  # No detected_language
        )

        result = node(state)

        # Should default to English (no translation)
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == "Test response"

    def test_same_language_no_translation(self, node):
        """Test that same language doesn't trigger translation"""
        node.hf_api_token = "test_token"  # Has token but same language

        state = GraphState(
            messages=[AIMessage(content="Test response")],
            metadata={"detected_language": "en"},  # Same as response
        )

        result = node(state)

        # Should not call translation API for same language
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == "Test response"

    @patch("nd_conversation_agent.nodes.response_formatter.requests.post")
    def test_translation_empty_result(self, mock_post, node):
        """Test behavior when translation returns empty result"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = []  # Empty response
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response

        node.hf_api_token = "test_token"
        original_content = "This is a test response."
        state = GraphState(
            messages=[AIMessage(content=original_content)],
            metadata={"detected_language": "es"},
        )

        result = node(state)

        # Should fall back to original content on empty translation
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == original_content

    def test_multiple_messages_only_updates_last(self, node):
        """Test that only the last AIMessage is updated"""
        state = GraphState(
            messages=[
                HumanMessage(content="First user message"),
                AIMessage(content="First AI response"),
                HumanMessage(content="Second user message"),
                AIMessage(content="Second AI response to format"),
            ],
            metadata={"detected_language": "en"},
        )

        original_first_ai = state["messages"][1]
        original_last_ai = state["messages"][3]

        result = node(state)

        # Should only update the last AIMessage
        assert result["messages"][1] is original_first_ai  # Unchanged
        assert result["messages"][1].content == "First AI response"
        assert result["messages"][3] is original_last_ai  # Same object
        # Content may be formatted but same object reference

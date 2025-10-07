import pytest
from unittest.mock import Mock, patch
from langgraph.types import Command
from langchain.schema import AIMessage, HumanMessage
from nd_conversation_agent.nodes import ResponseCheckerNode
from nd_conversation_agent.schemas import GraphState


class TestResponseCheckerNode:
    @pytest.fixture
    def node(self):
        with (
            patch("nd_conversation_agent.nodes.response_checker.genai.configure"),
            patch("nd_conversation_agent.nodes.response_checker.genai.GenerativeModel"),
        ):
            return ResponseCheckerNode()

    def test_initialization(self, node):
        """Test node initialization"""
        assert node is not None
        assert hasattr(node, "checker_api_key")
        assert hasattr(node, "model")
        assert node.MAX_RETRIES == 3

    def test_no_checker_api_key_skips_check(self, node):
        """Test behavior when no API key is available"""
        node.checker_api_key = None  # Simulate no API key

        state = GraphState(
            messages=[AIMessage(content="Test response")],
            metadata={"english_input": "Test query"},
        )

        result = node(state)

        assert isinstance(result, Command)
        assert result.goto == "response_formatter"
        assert result.update["checker_retries"] == 0

    def test_no_messages_found(self, node):
        """Test behavior when no messages are in state"""
        state = GraphState(messages=[])

        result = node(state)

        assert isinstance(result, Command)
        assert result.goto == "response_formatter"
        assert result.update["checker_reason"] == "No messages found"
        assert result.update["checker_retries"] == 0

    def test_last_message_not_ai_message(self, node):
        """Test behavior when last message is not an AIMessage"""
        state = GraphState(
            messages=[HumanMessage(content="User message")],
            metadata={"english_input": "Test query"},
        )

        result = node(state)

        assert isinstance(result, Command)
        assert result.goto == "response_formatter"
        assert result.update["checker_reason"] == "Last message not AIMessage"
        assert result.update["checker_retries"] == 0

    @patch("nd_conversation_agent.nodes.response_checker.genai.GenerativeModel")
    def test_check_passed_proceeds_to_formatter(self, mock_model, node):
        """Test behavior when checker returns PASS"""
        mock_model_instance = Mock()
        mock_response = Mock()
        mock_response.text = "PASS - Response looks good"
        mock_model_instance.generate_content.return_value = mock_response
        mock_model.return_value = mock_model_instance

        state = GraphState(
            messages=[AIMessage(content="This is a good response")],
            metadata={"english_input": "Test query"},
        )

        result = node(state)

        assert isinstance(result, Command)
        assert result.goto == "response_formatter"
        assert result.update["checker_reason"] is None
        assert result.update["checker_retries"] == 0

    @patch("nd_conversation_agent.nodes.response_checker.genai.GenerativeModel")
    def test_check_failed_max_retries_reached(self, mock_model, node):
        """Test behavior when max retries are reached"""
        mock_model_instance = Mock()
        mock_response = Mock()
        mock_response.text = "FAIL - Response is still bad"
        mock_model_instance.generate_content.return_value = mock_response
        mock_model.return_value = mock_model_instance

        state = GraphState(
            messages=[AIMessage(content="Poor response")],
            metadata={"english_input": "Test query"},
            checker_retries=3,  # Already at max retries
        )

        result = node(state)

        assert isinstance(result, Command)
        assert result.goto == "response_formatter"  # Proceed anyway

    @patch("nd_conversation_agent.nodes.response_checker.genai.GenerativeModel")
    def test_checker_api_exception(self, mock_model, node):
        """Test behavior when Gemini API raises an exception"""
        mock_model_instance = Mock()
        mock_model_instance.generate_content.side_effect = Exception("API timeout")
        mock_model.return_value = mock_model_instance

        state = GraphState(
            messages=[AIMessage(content="Test response")],
            metadata={"english_input": "Test query"},
            checker_retries=1,
        )

        result = node(state)

        assert isinstance(result, Command)
        assert result.goto == "response_formatter"
        assert result.update["checker_retries"] == 0  # Retry count preserved

    @patch("nd_conversation_agent.nodes.response_checker.genai.GenerativeModel")
    def test_various_pass_responses(self, mock_model, node):
        """Test that various PASS responses are handled correctly"""
        pass_responses = [
            "PASS",
            "PASS - everything looks good",
            "pass",  # lowercase
            "Pass - response is adequate",
        ]

        for response_text in pass_responses:
            mock_model_instance = Mock()
            mock_response = Mock()
            mock_response.text = response_text
            mock_model_instance.generate_content.return_value = mock_response
            mock_model.return_value = mock_model_instance

            state = GraphState(
                messages=[AIMessage(content="Good response")],
                metadata={"english_input": "Test query"},
            )

            result = node(state)

            assert result.goto == "response_formatter"
            assert result.update["checker_reason"] is None
            assert result.update["checker_retries"] == 0

    def test_initial_retry_count_zero(self, node):
        """Test that retry count starts at 0 when not provided"""
        node.checker_api_key = None  # Skip API check

        state = GraphState(
            messages=[AIMessage(content="Response")],
            metadata={"english_input": "Test query"},
            # No checker_retries provided
        )

        result = node(state)

        assert result.update["checker_retries"] == 0

    @patch("nd_conversation_agent.nodes.response_checker.genai.GenerativeModel")
    def test_case_insensitive_pass_check(self, mock_model, node):
        """Test that PASS check is case insensitive"""
        mock_model_instance = Mock()
        mock_response = Mock()
        mock_response.text = "pass - all good"  # lowercase
        mock_model_instance.generate_content.return_value = mock_response
        mock_model.return_value = mock_model_instance

        state = GraphState(
            messages=[AIMessage(content="Response")],
            metadata={"english_input": "Test query"},
        )

        result = node(state)

        assert result.goto == "response_formatter"
        assert result.update["checker_reason"] is None

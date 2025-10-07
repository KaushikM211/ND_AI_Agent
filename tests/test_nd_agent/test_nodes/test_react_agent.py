import pytest
from unittest.mock import Mock
from nd_conversation_agent.nodes import ReactAgentNode
from nd_conversation_agent.schemas import GraphState, AgentResponse
from langchain.schema import HumanMessage, AIMessage


class TestReactAgentNode:
    @pytest.fixture
    def mock_agent(self):
        mock_agent = Mock()
        mock_agent.process_query.return_value = AgentResponse(
            response="Mocked agent response",
            tools_used=["weather_tool", "calculator"],
            source="agent",
            context={"location": "London"},
        )
        return mock_agent

    @pytest.fixture
    def node(self, mock_agent):
        return ReactAgentNode(agent=mock_agent)

    def test_successful_agent_processing_with_english_input(self, node, mock_agent):
        """Test successful processing when english_input is in metadata"""
        state = GraphState(
            messages=[HumanMessage(content="What's the weather?")],
            metadata={
                "detected_language": "en",
                "english_input": "What's the weather in London?",
            },
        )

        result = node(state)

        # Verify agent was called with correct input
        mock_agent.process_query.assert_called_once_with(
            "What's the weather in London?"
        )

        # Verify metadata was updated
        assert result["metadata"]["tools_used"] == ["weather_tool", "calculator"]
        assert result["metadata"]["source"] == "agent"

        # Verify AI message was appended
        assert len(result["messages"]) == 2
        assert isinstance(result["messages"][1], AIMessage)
        assert result["messages"][1].content == "Mocked agent response"

    def test_successful_agent_processing_fallback_to_last_message(
        self, node, mock_agent
    ):
        """Test processing when using last message content as fallback"""
        state = GraphState(
            messages=[HumanMessage(content="What's the weather in London?")],
            metadata={"detected_language": "en"},  # No english_input
        )

        result = node(state)

        # Verify agent was called with last message content
        mock_agent.process_query.assert_called_once_with(
            "What's the weather in London?"
        )

        # Verify AI message was appended
        assert len(result["messages"]) == 2
        assert result["messages"][1].content == "Mocked agent response"

    def test_no_english_input_found(self, node, mock_agent):
        """Test behavior when no english input is available"""
        state = GraphState(
            messages=[],  # No messages
            metadata={},  # No english_input
        )

        result = node(state)

        # Verify agent was not called
        mock_agent.process_query.assert_not_called()

        # Verify error message was appended
        assert len(result["messages"]) == 1
        assert result["messages"][0].content == "No valid input provided to process."

    def test_empty_english_input(self, node, mock_agent):
        """Test behavior when english input is empty"""
        state = GraphState(
            messages=[HumanMessage(content="")], metadata={"english_input": ""}
        )

        result = node(state)

        # Verify agent was not called
        mock_agent.process_query.assert_not_called()

        # Verify error message was appended
        assert len(result["messages"]) == 2
        assert result["messages"][1].content == "No valid input provided to process."

    def test_agent_raises_exception(self, node, mock_agent):
        """Test error handling when agent raises an exception"""
        mock_agent.process_query.side_effect = Exception("Agent processing failed")

        state = GraphState(
            messages=[HumanMessage(content="Test query")],
            metadata={"english_input": "Test query"},
        )

        result = node(state)

        # Verify error message was appended
        assert len(result["messages"]) == 2
        assert "Agent error" in result["messages"][1].content
        assert "Agent processing failed" in result["messages"][1].content

    def test_agent_returns_empty_response(self, node, mock_agent):
        """Test behavior when agent returns empty response"""
        mock_agent.process_query.return_value = AgentResponse(
            response="",  # Empty string response
            tools_used=[],
            source="agent",
            context={},
        )

        state = GraphState(
            messages=[HumanMessage(content="Test query")],
            metadata={"english_input": "Test query"},
        )

        result = node(state)

        # Verify fallback message was appended
        assert len(result["messages"]) == 2
        assert result["messages"][1].content == "No response generated."

    def test_agent_returns_whitespace_only_response(self, node, mock_agent):
        """Test behavior when agent returns only whitespace"""
        mock_agent.process_query.return_value = AgentResponse(
            response="   ",  # Whitespace only
            tools_used=[],
            source="agent",
            context={},
        )

        state = GraphState(
            messages=[HumanMessage(content="Test query")],
            metadata={"english_input": "Test query"},
        )

        result = node(state)

        # Verify fallback message was appended
        assert len(result["messages"]) == 2
        assert result["messages"][1].content == "No response generated."

    def test_agent_returns_none_response(self, node, mock_agent):
        """Test behavior when agent returns None response - this should fail validation"""
        # Since AgentResponse validates response is string, we need to mock differently
        # Create a mock that bypasses validation for this specific test
        invalid_response = Mock()
        invalid_response.response = (
            None  # This simulates what happens if response is None
        )
        invalid_response.tools_used = []
        invalid_response.source = "agent"
        invalid_response.context = {}

        mock_agent.process_query.return_value = invalid_response

        state = GraphState(
            messages=[HumanMessage(content="Test query")],
            metadata={"english_input": "Test query"},
        )

        result = node(state)

        # Since response is None, the node should catch this and use fallback
        assert len(result["messages"]) == 2
        assert result["messages"][1].content == "No response generated."

    def test_metadata_preservation(self, node, mock_agent):
        """Test that existing metadata is preserved when updating"""
        state = GraphState(
            messages=[HumanMessage(content="Test query")],
            metadata={
                "detected_language": "en",
                "english_input": "Test query",
                "existing_field": "existing_value",
            },
        )

        result = node(state)

        # Verify existing metadata is preserved
        assert result["metadata"]["existing_field"] == "existing_value"
        # Verify new metadata is added
        assert result["metadata"]["tools_used"] == ["weather_tool", "calculator"]
        assert result["metadata"]["source"] == "agent"

    def test_multiple_messages_scenario(self, node, mock_agent):
        """Test behavior with multiple existing messages"""
        state = GraphState(
            messages=[
                HumanMessage(content="First message"),
                HumanMessage(content="Second message"),
                AIMessage(content="Previous AI response"),
            ],
            metadata={"english_input": "Process this query"},
        )

        result = node(state)

        # Verify agent was called with correct input
        mock_agent.process_query.assert_called_once_with("Process this query")

        # Verify new AI message was appended (total 4 messages now)
        assert len(result["messages"]) == 4
        assert result["messages"][3].content == "Mocked agent response"

    def test_agent_response_missing_attributes(self, node, mock_agent):
        """Test behavior when agent response has missing attributes"""
        # Create a minimal mock that might occur in edge cases
        minimal_response = Mock()
        minimal_response.response = "Valid response but missing other attrs"
        # Don't set tools_used, source, etc.

        mock_agent.process_query.return_value = minimal_response

        state = GraphState(
            messages=[HumanMessage(content="Test query")],
            metadata={"english_input": "Test query"},
        )

        result = node(state)

        # Should still process successfully with default values for missing attrs
        assert len(result["messages"]) == 2
        assert result["messages"][1].content == "Valid response but missing other attrs"

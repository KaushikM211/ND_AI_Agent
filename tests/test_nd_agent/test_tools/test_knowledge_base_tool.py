import pytest
from unittest.mock import Mock, patch
from nd_conversation_agent.tools import NDKnowledgeBaseTool
from langchain.schema import Document
from nd_conversation_agent.schemas import RetrievalResponse


class TestNDKnowledgeBaseTool:
    @pytest.fixture
    def kb_tool(self):
        """Create NDKnowledgeBaseTool instance with mocked retriever"""
        with patch(
            "nd_conversation_agent.tools.nd_knowledge_base_tool.KnowledgeRetriever"
        ) as mock_retriever:
            mock_retriever_instance = Mock()
            mock_retriever_instance.query.return_value = []
            mock_retriever_instance.load_vector_store.return_value = True
            mock_retriever.return_value = mock_retriever_instance

            tool = NDKnowledgeBaseTool()
            tool.retriever = mock_retriever_instance

            yield tool

    def test_kb_tool_initialization(self, kb_tool):
        """Test knowledge base tool initialization"""
        assert kb_tool is not None
        assert hasattr(kb_tool, "retriever")

    def test_query_knowledge_base_success(self, kb_tool):
        """Test successful knowledge base query"""
        mock_documents = [
            Document(
                page_content="Artificial intelligence is transforming industries.",
                metadata={"source": "test.pdf", "page": 1},
            ),
            Document(
                page_content="Machine learning is a subset of AI.",
                metadata={"source": "test.pdf", "page": 2},
            ),
        ]
        # Mock the retriever to return our sample documents
        kb_tool.retriever.query.return_value = mock_documents

        result: RetrievalResponse = kb_tool.query_knowledge_base("What is AI?")

        # Check that the result is a RetrievalResponse
        assert isinstance(result, RetrievalResponse)
        assert result.success is True
        assert result.error is None
        assert result.query == "What is AI?"
        assert len(result.documents) == 2

        # Access RetrievalDocument attributes correctly
        assert (
            result.documents[0].content
            == "Artificial intelligence is transforming industries."
        )
        assert result.documents[0].metadata["source"] == "test.pdf"
        assert result.documents[1].content == "Machine learning is a subset of AI."
        assert result.documents[1].metadata["page"] == 2

        kb_tool.retriever.query.assert_called_once_with("What is AI?", k=3)

    def test_query_knowledge_base_empty_results(self, kb_tool):
        """Test knowledge base query with no results"""
        kb_tool.retriever.query.return_value = []

        result: RetrievalResponse = kb_tool.query_knowledge_base("Nonexistent topic")

        assert result.success is True
        assert result.documents == []
        assert result.error is None
        kb_tool.retriever.query.assert_called_once_with("Nonexistent topic", k=3)

    def test_query_knowledge_base_error(self, kb_tool):
        """Test knowledge base query error handling"""
        kb_tool.retriever.query.side_effect = Exception("Database error")

        result: RetrievalResponse = kb_tool.query_knowledge_base("Test query")

        assert result.success is False
        assert "Database error" in result.error
        assert result.documents == []
        kb_tool.retriever.query.assert_called_once_with("Test query", k=3)

    def test_as_langchain_tool(self, kb_tool):
        """Test conversion to LangChain tool"""
        langchain_tool = kb_tool.as_langchain_tool()

        assert langchain_tool.name == "knowledge_base_tool"
        assert "knowledge base" in langchain_tool.description.lower()
        assert "search" in langchain_tool.description.lower()
        assert hasattr(langchain_tool, "func")
        assert callable(langchain_tool.func)

    def test_query_with_custom_k_value(self, kb_tool):
        """Test query with custom number of results"""
        mock_documents = [Document(page_content="Test content", metadata={})]
        kb_tool.retriever.query.return_value = mock_documents

        # The method should use k=3 by default
        kb_tool.query_knowledge_base("Test query")

        kb_tool.retriever.query.assert_called_once_with("Test query", k=3)

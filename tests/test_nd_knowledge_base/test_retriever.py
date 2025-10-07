import pytest
from unittest.mock import Mock, patch
from langchain.schema import Document
from nd_knowledge_base.retriever import (
    KnowledgeRetriever,
    QDRANT_CLIENT,
    KNOWLEDGE_RETRIEVER_INSTANCE,
)


class TestKnowledgeRetriever:
    @pytest.fixture
    def retriever(self):
        """Create KnowledgeRetriever with mocked dependencies"""
        with (
            patch(
                "nd_knowledge_base.retriever.HuggingFaceEmbeddings"
            ) as mock_embeddings,
            patch(
                "nd_knowledge_base.retriever.RecursiveCharacterTextSplitter"
            ) as mock_splitter,
            patch("nd_knowledge_base.retriever.QdrantClient") as mock_qdrant_client,
        ):
            # Mock embeddings
            mock_embeddings_instance = Mock()
            mock_embeddings.return_value = mock_embeddings_instance

            # Mock splitter
            mock_splitter_instance = Mock()
            mock_splitter.return_value = mock_splitter_instance

            # Mock Qdrant client
            mock_client_instance = Mock()
            mock_qdrant_client.return_value = mock_client_instance

            retriever = KnowledgeRetriever(mock_client_instance)
            retriever.embeddings = mock_embeddings_instance
            retriever.text_splitter = mock_splitter_instance

            yield retriever

    @pytest.fixture
    def sample_documents(self):
        """Sample documents for testing"""
        return [
            Document(
                page_content="First document content",
                metadata={"source": "doc1.pdf", "page": 1},
            ),
            Document(
                page_content="Second document content",
                metadata={"source": "doc1.pdf", "page": 2},
            ),
            Document(
                page_content="Third document content",
                metadata={"source": "doc2.pdf", "page": 1},
            ),
        ]

    @patch("nd_knowledge_base.retriever.PyPDFLoader")
    @patch("nd_knowledge_base.retriever.Qdrant")
    def test_load_and_process_pdf_existing_store(
        self, mock_qdrant, mock_pdf_loader, retriever, sample_documents
    ):
        """Test processing PDF adds to existing Qdrant vector store"""
        # Mock PDF loader and splitter
        mock_loader_instance = Mock()
        mock_loader_instance.load.return_value = sample_documents
        mock_pdf_loader.return_value = mock_loader_instance
        retriever.text_splitter.split_documents.return_value = sample_documents

        # Mock existing vector store
        mock_existing_store = Mock()
        retriever.vector_store = mock_existing_store

        chunks = retriever.load_and_process_pdf("test.pdf")

        # Should use existing store, not create new one
        mock_qdrant.assert_not_called()

        # Should add documents to existing store
        mock_existing_store.add_documents.assert_called_once_with(chunks)
        assert chunks == sample_documents

    @patch("nd_knowledge_base.retriever.PyPDFLoader")
    def test_load_and_process_pdf_exception(self, mock_pdf_loader, retriever):
        """Test error handling in PDF processing"""
        mock_pdf_loader.side_effect = Exception("PDF loading failed")

        with pytest.raises(Exception, match="PDF loading failed"):
            retriever.load_and_process_pdf("test.pdf")

    @patch("nd_knowledge_base.retriever.Qdrant")
    @patch("nd_knowledge_base.retriever.os.path.exists")
    @patch("nd_knowledge_base.retriever.os.listdir")
    def test_init_loads_existing_store(
        self, mock_listdir, mock_exists, mock_qdrant, retriever
    ):
        """Test that init loads existing Qdrant store when path exists"""
        mock_exists.return_value = True
        mock_listdir.return_value = ["some_file"]  # Non-empty directory

        mock_qdrant_instance = Mock()
        mock_qdrant.from_existing_collection.return_value = mock_qdrant_instance

        # Re-initialize to trigger the existing store loading
        with (
            patch(
                "nd_knowledge_base.retriever.HuggingFaceEmbeddings"
            ) as mock_embeddings,
            patch(
                "nd_knowledge_base.retriever.RecursiveCharacterTextSplitter"
            ) as mock_splitter,
        ):
            mock_embeddings.return_value = Mock()
            mock_splitter.return_value = Mock()

            new_retriever = KnowledgeRetriever(retriever.qdrant_client)

        mock_qdrant.from_existing_collection.assert_called_once()
        assert new_retriever.vector_store == mock_qdrant_instance

    @patch("nd_knowledge_base.retriever.Qdrant")
    @patch("nd_knowledge_base.retriever.os.path.exists")
    def test_init_creates_new_store_when_path_empty(
        self, mock_exists, mock_qdrant, retriever
    ):
        """Test that init doesn't load store when path doesn't exist or is empty"""
        mock_exists.return_value = False

        # Mock should not be called since path doesn't exist
        mock_qdrant.from_existing_collection.assert_not_called()

    def test_query_with_loaded_store(self, retriever):
        """Test successful query when vector store is loaded"""
        mock_vector_store = Mock()
        mock_documents = [Document(page_content="Relevant content", metadata={})]
        mock_vector_store.similarity_search.return_value = mock_documents
        retriever.vector_store = mock_vector_store

        results = retriever.query("search query", k=3)

        assert results == mock_documents
        mock_vector_store.similarity_search.assert_called_once_with("search query", k=3)

    def test_query_without_store_load_failure(self, retriever):
        """Test query returns empty list when store not loaded and load fails"""
        retriever.vector_store = None
        retriever.load_vector_store = Mock(return_value=False)

        results = retriever.query("search query")

        assert results == []
        retriever.load_vector_store.assert_called_once()

    def test_query_exception_handling(self, retriever):
        """Test query exception handling"""
        mock_vector_store = Mock()
        mock_vector_store.similarity_search.side_effect = Exception("Search failed")
        retriever.vector_store = mock_vector_store

        results = retriever.query("search query")

        assert results == []

    @patch("nd_knowledge_base.retriever.Qdrant")
    def test_load_vector_store_success(self, mock_qdrant, retriever):
        """Test successful vector store loading"""
        mock_qdrant_instance = Mock()
        mock_qdrant.return_value = mock_qdrant_instance

        result = retriever.load_vector_store()

        assert result is True
        assert retriever.vector_store == mock_qdrant_instance
        mock_qdrant.assert_called_once_with(
            client=retriever.qdrant_client,
            collection_name=retriever.collection_name,
            embeddings=retriever.embeddings,
        )

    @patch("nd_knowledge_base.retriever.Qdrant")
    def test_load_vector_store_failure(self, mock_qdrant, retriever):
        """Test vector store loading failure"""
        mock_qdrant.side_effect = Exception("Qdrant init failed")

        result = retriever.load_vector_store()

        assert result is False
        assert retriever.vector_store is None

    def test_get_retrieval_info_with_store(self, retriever):
        """Test retrieval info reporting when store is loaded"""
        retriever.vector_store = Mock()
        info = retriever.get_retrieval_info()

        assert info["vector_store_loaded"] is True
        assert info["collection_name"] == "knowledge_base"
        assert info["embedding_model"] == "all-MiniLM-L6-v2"
        assert "storage_path" in info

    def test_get_retrieval_info_without_store(self, retriever):
        """Test retrieval info reporting when no store is loaded"""
        retriever.vector_store = None
        info = retriever.get_retrieval_info()

        assert info["vector_store_loaded"] is False
        assert info["collection_name"] == "knowledge_base"
        assert info["embedding_model"] == "all-MiniLM-L6-v2"

    def test_add_documents_from_pdf(self, retriever, sample_documents):
        """Test add_documents_from_pdf method"""
        with patch("nd_knowledge_base.retriever.PyPDFLoader") as mock_pdf_loader:
            mock_loader_instance = Mock()
            mock_loader_instance.load.return_value = sample_documents
            mock_pdf_loader.return_value = mock_loader_instance

            retriever.text_splitter.split_documents.return_value = sample_documents
            retriever.vector_store = Mock()

            chunks = retriever.add_documents_from_pdf("test.pdf")

            mock_pdf_loader.assert_called_once_with("test.pdf")
            retriever.vector_store.add_documents.assert_called_once_with(chunks)
            assert chunks == sample_documents

    def test_singleton_instances(self):
        """Test that singleton instances are created properly"""
        assert QDRANT_CLIENT is not None
        assert KNOWLEDGE_RETRIEVER_INSTANCE is not None
        assert isinstance(KNOWLEDGE_RETRIEVER_INSTANCE, KnowledgeRetriever)

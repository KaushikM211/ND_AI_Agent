import pytest
import tempfile
import os
from unittest.mock import Mock, patch
from langchain.schema import Document
from nd_knowledge_base.document_processor import DocumentProcessor


class TestDocumentProcessor:
    @pytest.fixture
    def processor(self):
        """Create DocumentProcessor instance"""
        return DocumentProcessor()

    @pytest.fixture
    def sample_pdf_path(self):
        """Create a temporary PDF file for testing"""
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            # Write minimal PDF content
            f.write(
                b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\nxref\ntrailer\n<<>>\nstartxref\n%%EOF"
            )
            temp_path = f.name

        yield temp_path
        os.unlink(temp_path)

    @patch("nd_knowledge_base.document_processor.PyPDFLoader")
    def test_load_pdf_success(self, mock_loader, processor, sample_pdf_path):
        """Test successful PDF loading"""
        # Mock documents
        mock_documents = [
            Document(
                page_content="Page 1 content",
                metadata={"source": sample_pdf_path, "page": 1},
            ),
            Document(
                page_content="Page 2 content",
                metadata={"source": sample_pdf_path, "page": 2},
            ),
        ]

        mock_loader_instance = Mock()
        mock_loader_instance.load.return_value = mock_documents
        mock_loader.return_value = mock_loader_instance

        result = processor.load_pdf(sample_pdf_path)

        assert result == mock_documents
        mock_loader.assert_called_once_with(sample_pdf_path)
        mock_loader_instance.load.assert_called_once()

    @patch("nd_knowledge_base.document_processor.PyPDFLoader")
    def test_load_pdf_file_not_found(self, mock_loader, processor):
        """Test PDF loading with non-existent file"""
        mock_loader.side_effect = FileNotFoundError("File not found")

        with pytest.raises(Exception) as exc_info:
            processor.load_pdf("nonexistent.pdf")

        assert "File not found" in str(exc_info.value)

    @patch("nd_knowledge_base.document_processor.PyPDFLoader")
    def test_load_pdf_loader_error(self, mock_loader, processor, sample_pdf_path):
        """Test PDF loading with loader error"""
        mock_loader_instance = Mock()
        mock_loader_instance.load.side_effect = Exception("PDF parsing error")
        mock_loader.return_value = mock_loader_instance

        with pytest.raises(Exception) as exc_info:
            processor.load_pdf(sample_pdf_path)

        assert "PDF parsing error" in str(exc_info.value)

    def test_process_documents(self, processor):
        """Test document processing and chunking"""
        documents = [
            Document(
                page_content="Short content", metadata={"source": "test.pdf", "page": 1}
            ),
            Document(
                page_content="This is a longer document content that should be split into multiple chunks because it exceeds the typical chunk size threshold for processing.",
                metadata={"source": "test.pdf", "page": 2},
            ),
        ]

        processed_docs = processor.process_documents(documents)

        assert isinstance(processed_docs, list)
        assert all(isinstance(doc, Document) for doc in processed_docs)
        # The longer document should be split into chunks
        assert len(processed_docs) >= len(documents)

    def test_process_documents_empty(self, processor):
        """Test processing empty document list"""
        result = processor.process_documents([])

        assert result == []

    def test_get_processing_stats(self, processor):
        """Test processing statistics calculation"""
        documents = [
            Document(
                page_content="First document",
                metadata={"source": "test.pdf", "page": 1},
            ),
            Document(
                page_content="Second document",
                metadata={"source": "test.pdf", "page": 2},
            ),
            Document(
                page_content="Third document",
                metadata={"source": "test2.pdf", "page": 1},
            ),
        ]

        processed_docs = processor.process_documents(documents)
        stats = processor.get_processing_stats(documents, processed_docs)

        assert isinstance(stats, dict)
        assert "original_count" in stats
        assert "processed_count" in stats
        assert "chunk_ratio" in stats
        assert stats["original_count"] == 3
        assert stats["processed_count"] == len(processed_docs)
        assert isinstance(stats["chunk_ratio"], float)

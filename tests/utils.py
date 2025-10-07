import tempfile
import os
from langchain.schema import Document


def create_temp_pdf(content: bytes = None) -> str:
    """
    Create a temporary PDF file for testing

    Args:
        content: PDF content bytes. If None, creates minimal PDF.

    Returns:
        str: Path to temporary PDF file
    """
    if content is None:
        content = (
            b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\nxref\ntrailer\n<<>>\nstartxref\n%%EOF"
        )

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(content)
        return f.name


def cleanup_temp_file(file_path: str) -> None:
    """
    Clean up temporary file

    Args:
        file_path: Path to temporary file
    """
    if os.path.exists(file_path):
        os.unlink(file_path)


def create_sample_documents(count: int = 3) -> list[Document]:
    """
    Create sample documents for testing

    Args:
        count: Number of documents to create

    Returns:
        list[Document]: List of sample documents
    """
    documents = []
    for i in range(count):
        doc = Document(
            page_content=f"This is sample document content {i + 1} for testing purposes.",
            metadata={"source": f"test_{i + 1}.pdf", "page": i + 1, "test": True},
        )
        documents.append(doc)

    return documents


def assert_document_structure(documents: list[Document]) -> None:
    """
    Assert that documents have correct structure

    Args:
        documents: List of documents to validate
    """
    assert isinstance(documents, list)
    for doc in documents:
        assert hasattr(doc, "page_content")
        assert hasattr(doc, "metadata")
        assert isinstance(doc.page_content, str)
        assert isinstance(doc.metadata, dict)

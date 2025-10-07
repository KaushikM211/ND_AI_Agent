import pytest
import tempfile
import os
from unittest.mock import patch


@pytest.fixture(autouse=True)
def mock_settings():
    """Mock settings for all tests"""
    with patch.dict(
        os.environ,
        {
            "GEMINI_API_KEY": "test-gemini-key",
            "OPENWEATHER_API_KEY": "test-weather-key",
            "LANGSMITH_TRACING": "false",
            "VECTOR_STORE_PATH": "./test_vector_store",
            "DEBUG": "true",
        },
    ):
        yield


@pytest.fixture
def sample_pdf_file():
    """Create a sample PDF file for testing"""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(b"%PDF-1.4 fake pdf content")
        temp_path = f.name

    yield temp_path
    os.unlink(temp_path)


@pytest.fixture
def mock_weather_response():
    """Mock weather API response"""
    return {
        "location": "London",
        "temperature": 15.5,
        "humidity": 80,
        "description": "cloudy",
        "wind_speed": 5.0,
        "success": True,
        "error": None,
    }


@pytest.fixture
def mock_retrieval_response():
    """Mock knowledge base retrieval response"""
    return {
        "documents": [
            {
                "content": "Sample document content about AI and machine learning.",
                "metadata": {"source": "test.pdf", "page": 1},
            }
        ],
        "query": "test query",
        "success": True,
        "error": None,
    }


@pytest.fixture
def sample_documents():
    """Create sample documents for testing"""
    from langchain.schema import Document

    return [
        Document(
            page_content="First document content for testing.",
            metadata={"source": "test1.pdf", "page": 1},
        ),
        Document(
            page_content="Second document content with more information.",
            metadata={"source": "test1.pdf", "page": 2},
        ),
        Document(
            page_content="Third document from different source.",
            metadata={"source": "test2.pdf", "page": 1},
        ),
    ]

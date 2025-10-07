from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Process PDF documents for the knowledge base"""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )

    def load_pdf(self, pdf_path: str) -> List[Document]:
        """
        Load and extract text from a PDF file

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of Document objects
        """
        try:
            logger.info(f"Loading PDF: {pdf_path}")
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages from PDF")
            return documents

        except Exception as e:
            logger.error(f"Failed to load PDF {pdf_path}: {e}")
            raise Exception(f"PDF loading failed: {str(e)}")

    def process_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks for vector storage

        Args:
            documents: List of Document objects to process

        Returns:
            List of chunked Document objects
        """
        try:
            if not documents:
                return []

            logger.info(f"Processing {len(documents)} documents")
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"Created {len(chunks)} chunks from documents")
            return chunks

        except Exception as e:
            logger.error(f"Document processing failed: {e}")
            raise Exception(f"Document processing failed: {str(e)}")

    def get_processing_stats(
        self, original_docs: List[Document], processed_docs: List[Document]
    ) -> Dict[str, Any]:
        """
        Get statistics about document processing

        Args:
            original_docs: Original documents before processing
            processed_docs: Documents after processing/chunking

        Returns:
            Dictionary with processing statistics
        """
        return {
            "original_count": len(original_docs),
            "processed_count": len(processed_docs),
            "chunk_ratio": len(processed_docs) / len(original_docs)
            if original_docs
            else 0,
            "average_chunks_per_doc": len(processed_docs) / len(original_docs)
            if original_docs
            else 0,
        }

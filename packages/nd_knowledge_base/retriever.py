import os
import logging
from typing import List, Dict, Any
from langchain.schema import Document
from langchain_qdrant import Qdrant
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from nd_conversation_agent.settings import settings
from qdrant_client import QdrantClient


logger = logging.getLogger(__name__)


class KnowledgeRetriever:
    """Retriever for knowledge base operations using embedded Qdrant (single instance only)"""

    def __init__(self, Qdrant_client):
        # === Setup ===
        self.qdrant_path = os.path.abspath(
            settings.vector_store_path or "./data/vector_store"
        )
        self.qdrant_client = Qdrant_client
        self.collection_name = "knowledge_base"
        # Ensure directory exists
        os.makedirs(self.qdrant_path, exist_ok=True)

        # === Initialize embeddings ===
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
        )

        # === Initialize text splitter ===
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )

        # === Vector store (initialized lazily) ===
        self.vector_store = None

        # Initialize vector store only if not already initialized
        if os.path.exists(self.qdrant_path) and os.listdir(self.qdrant_path):
            try:
                logger.info("Loading existing Qdrant store...")
                self.vector_store = Qdrant.from_existing_collection(
                    client=self.qdrant_client,
                    embedding=self.embeddings,
                    path=self.qdrant_path,
                    collection_name=self.collection_name,
                )
                logger.info("✅ Loaded existing vector store")
            except Exception as e:
                logger.warning(f"Failed to load existing vector store: {e}")
                self.vector_store = None

        logger.info("✅ KnowledgeRetriever initialized with embedded Qdrant")
        logger.info(f"Storage path: {self.qdrant_path}")
        logger.info(f"Collection: {self.collection_name}")

    def load_and_process_pdf(self, pdf_path: str) -> List[Document]:
        """Load and process PDF from file path"""
        try:
            logger.info(f"📄 Processing PDF path: {pdf_path}")

            # Load and split the PDF
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"Split into {len(chunks)} chunks")

            # Store embeddings in embedded Qdrant
            # Initialize vector store if first time
            if self.vector_store is None:
                self.vector_store = Qdrant(
                    client=self.qdrant_client,
                    collection_name=self.collection_name,
                    embeddings=self.embeddings,
                )
                logger.info("✅ Stored embeddings in new vector store")
            else:
                # Add documents sequentially
                self.vector_store.add_documents(chunks)
                logger.info("✅ Added new chunks to existing vector store")

            return chunks

        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            raise

    def add_documents_from_pdf(self, pdf_path):
        documents = PyPDFLoader(pdf_path).load()
        chunks = self.text_splitter.split_documents(documents)
        self.vector_store.add_documents(chunks)
        return chunks

    def load_vector_store(self) -> bool:
        """Load existing Qdrant vector store"""
        try:
            self.vector_store = Qdrant(
                client=self.qdrant_client,
                collection_name=self.collection_name,
                embeddings=self.embeddings,
            )
            logger.info("✅ Loaded existing Qdrant vector store")
            return True
        except Exception as e:
            logger.warning(f"Failed to load vector store: {e}")
            return False

    def query(self, query: str, k: int = 3) -> List[Document]:
        """Query stored knowledge"""
        if self.vector_store is None:
            if not self.load_vector_store():
                logger.warning("⚠️ No vector store loaded.")
                return []

        try:
            results = self.vector_store.similarity_search(query, k=k)
            logger.info(f"🔍 Found {len(results)} matching chunks")
            return results
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return []

    def get_retrieval_info(self) -> Dict[str, Any]:
        """Return metadata about the retriever"""
        return {
            "vector_store_loaded": self.vector_store is not None,
            "collection_name": self.collection_name,
            "embedding_model": "all-MiniLM-L6-v2",
            "storage_path": self.qdrant_path,
        }

    def clear_knowledge_base(self):
        """Completely remove stored data"""
        try:
            import shutil

            shutil.rmtree(self.qdrant_path, ignore_errors=True)
            os.makedirs(self.qdrant_path, exist_ok=True)
            self.vector_store = None
            logger.info("🧹 Cleared embedded Qdrant knowledge base")
        except Exception as e:
            logger.error(f"Failed to clear Qdrant storage: {e}")


QDRANT_CLIENT = QdrantClient(
    path=os.path.abspath(settings.vector_store_path or "./data/vector_store")
)
KNOWLEDGE_RETRIEVER_INSTANCE = KnowledgeRetriever(QDRANT_CLIENT)

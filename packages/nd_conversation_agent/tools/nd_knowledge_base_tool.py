from langchain.tools import Tool
import logging
from nd_knowledge_base.retriever import KnowledgeRetriever, KNOWLEDGE_RETRIEVER_INSTANCE

logger = logging.getLogger(__name__)


class NDKnowledgeBaseTool:
    """Tool for querying the knowledge base with a shared retriever."""

    def __init__(self, retriever: KnowledgeRetriever):
        self.retriever = retriever

    def query_knowledge_base(self, query: str) -> str:
        try:
            docs = self.retriever.query(query, k=3)
            if not docs:
                return "No relevant documents found."
            # Combine top-k docs into a readable string
            return "\n\n".join(
                [f"Doc {i + 1}: {doc.page_content}" for i, doc in enumerate(docs)]
            )
        except Exception as e:
            return f"Error querying KB: {e}"

    def as_langchain_tool(self) -> Tool:
        return Tool(
            name="knowledge_base_tool",
            description="Search for information in the knowledge base. Input should be a search query.",
            func=self.query_knowledge_base,
        )


ND_KB_INSTANCE = NDKnowledgeBaseTool(KNOWLEDGE_RETRIEVER_INSTANCE)

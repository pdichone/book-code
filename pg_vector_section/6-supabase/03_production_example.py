import os
import sys
from typing import Optional
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

load_dotenv()


SUPABASE_URL = os.getenv("SUPABASE_DATABASE_URL")

if not SUPABASE_URL:
    sys.exit(
        "SUPABASE_DATABASE_URL is not set. Add your project's Session pooler "
        "connection string to the .env file."
    )


# Configuration
@dataclass
class Config:
    # langchain-postgres connects through psycopg 3
    database_url: str = SUPABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)
    collection_name: str = "production_documents"

    # Model settings
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-6-luna"
    reasoning_effort: str = "none"  # gpt-6-luna is a reasoning model
    temperature: float = 0.0

    # Search settings
    default_k: int = 5
    min_similarity: float = 0.5


class RAGService:
    """Production-ready RAG service with pgvector"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self._vectorstore = None
        self._chain = None

    @property
    def vectorstore(self) -> PGVector:
        """Lazy initialization of vectorstore"""
        if self._vectorstore is None:
            embeddings = OpenAIEmbeddings(model=self.config.embedding_model)
            self._vectorstore = PGVector(
                embeddings=embeddings,
                collection_name=self.config.collection_name,
                connection=self.config.database_url,
                use_jsonb=True,
            )
        return self._vectorstore

    @property
    def chain(self):
        """Lazy initialization of RAG chain"""
        if self._chain is None:
            self._chain = self._create_chain()
        return self._chain

    def _create_chain(self):
        """Create the answer chain: it receives the retrieved context and the question"""
        llm = ChatOpenAI(
            model=self.config.chat_model,
            reasoning_effort=self.config.reasoning_effort,
            temperature=self.config.temperature,
        )

        prompt = ChatPromptTemplate.from_template(
            """
You are a helpful assistant. Answer the question based on the provided context.

Context:
{context}

Question: {question}

Answer concisely and accurately. If the context doesn't contain relevant information,
say "I don't have enough information to answer that question."
"""
        )

        return prompt | llm | StrOutputParser()

    def add_documents(self, documents: list[Document], ids: list[str]) -> list[str]:
        """Add documents, replacing any stored under the same IDs"""
        return self.vectorstore.add_documents(documents, ids=ids)

    def search(
        self, query: str, k: Optional[int] = None, filter_dict: Optional[dict] = None
    ) -> list[tuple[Document, float]]:
        """Search with optional filtering. Returns (document, similarity) pairs
        with similarity of at least min_similarity."""
        search_kwargs = {"k": k or self.config.default_k}
        if filter_dict:
            search_kwargs["filter"] = filter_dict

        # PGVector returns the cosine distance; similarity = 1 - distance
        results = self.vectorstore.similarity_search_with_score(query, **search_kwargs)
        return [
            (doc, 1 - distance)
            for doc, distance in results
            if 1 - distance >= self.config.min_similarity
        ]

    def ask_with_sources(self, question: str) -> dict:
        """Retrieve once, answer from those passages, and return them as sources"""
        results = self.search(question)
        context = "\n\n".join(doc.page_content for doc, _ in results)

        answer = self.chain.invoke({"context": context, "question": question})

        return {
            "answer": answer,
            "sources": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity": similarity,
                }
                for doc, similarity in results
            ],
        }

    def ask(self, question: str) -> str:
        """Ask a question and return only the answer"""
        return self.ask_with_sources(question)["answer"]


def main():
    print("=" * 60)
    print("Production RAG Service Demo")
    print("=" * 60)

    # Initialize service
    print("\n🚀 Initializing RAG service...")
    service = RAGService()
    print("✅ Service ready!")

    # Add sample documents
    print("\n📄 Adding sample documents...")
    sample_docs = [
        Document(
            page_content="pgvector is a PostgreSQL extension for vector similarity search. It supports exact and approximate nearest neighbor search.",
            metadata={"source": "docs", "topic": "pgvector"},
        ),
        Document(
            page_content="HNSW indexes provide fast approximate nearest neighbor search with configurable accuracy through ef_search parameter.",
            metadata={"source": "docs", "topic": "indexing"},
        ),
        Document(
            page_content="For production deployments, use connection pooling to efficiently manage database connections and avoid exhausting limits.",
            metadata={"source": "best-practices", "topic": "production"},
        ),
    ]

    # Fixed IDs: running the demo again replaces these documents
    ids = service.add_documents(sample_docs, ids=[d.metadata["topic"] for d in sample_docs])
    print(f"✅ Added {len(ids)} documents")

    # Test search
    print("\n🔍 Testing search...")
    results = service.search("How do I make pgvector faster?", k=3)
    for doc, score in results:
        print(f"   Similarity: {score:.4f} - {doc.page_content}")

    # Test RAG
    print("\n❓ Testing RAG...")
    question = "What is pgvector and how do I use it?"
    response = service.ask_with_sources(question)

    print(f"\nQuestion: {question}")
    print(f"\nAnswer: {response['answer']}")
    print(f"\nSources used: {len(response['sources'])}")
    for source in response["sources"]:
        print(f"   {source['similarity']:.4f}  {source['content']}")

    print("\n" + "=" * 60)
    print("✅ Production RAG service demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

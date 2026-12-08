from langchain_core.documents import Document

from vectorstore import get_vectorstore


def main():
    print("Connecting to vectorstore...")
    vectorstore = get_vectorstore()

    # Sample documents with metadata
    documents = [
        Document(
            page_content="Transformers use self-attention mechanisms to process input sequences in parallel, making them highly efficient for NLP tasks.",
            metadata={"source": "research", "category": "ml", "topic": "transformers"},
        ),
        Document(
            page_content="Chunking strategies such as recursive splitting and semantic chunking directly impact retrieval quality in RAG pipelines.",
            metadata={"source": "guide", "category": "retrieval", "topic": "chunking"},
        ),
        Document(
            page_content="IVFFlat indexes partition vectors into clusters using k-means, trading some recall accuracy for significantly faster search times.",
            metadata={"source": "guide", "category": "performance", "topic": "ivfflat"},
        ),
        Document(
            page_content="Prompt engineering techniques like chain-of-thought and few-shot examples help large language models produce more accurate outputs.",
            metadata={"source": "tutorial", "category": "llm", "topic": "prompting"},
        ),
        Document(
            page_content="Hybrid search combines keyword-based BM25 scoring with dense vector similarity to improve retrieval relevance across diverse queries.",
            metadata={
                "source": "research",
                "category": "retrieval",
                "topic": "hybrid_search",
            },
        ),
        Document(
            page_content="Fine-tuning embedding models on domain-specific data can dramatically improve similarity search results compared to general-purpose models.",
            metadata={"source": "guide", "category": "ml", "topic": "fine_tuning"},
        ),
        Document(
            page_content="Metadata filtering allows narrowing vector search results by structured fields like date, category, or author before ranking by similarity.",
            metadata={"source": "docs", "category": "retrieval", "topic": "filtering"},
        ),
        Document(
            page_content="Reranking models like cross-encoders score query-document pairs jointly, providing more accurate relevance rankings than bi-encoder retrieval alone.",
            metadata={
                "source": "research",
                "category": "retrieval",
                "topic": "reranking",
            },
        ),
    ]

    # Fixed IDs: running the script again replaces these documents
    # instead of adding copies
    ids = [doc.metadata["topic"] for doc in documents]

    print(f"Adding {len(documents)} documents...")
    vectorstore.add_documents(documents, ids=ids)
    print(f"✅ Added or updated {len(ids)} documents")

    # Verify with a quick search
    print("\n🔍 Quick verification search:")
    results = vectorstore.similarity_search("How do transformers work?", k=2)
    for i, doc in enumerate(results, 1):
        print(f"  {i}. {doc.page_content}")


if __name__ == "__main__":
    main()

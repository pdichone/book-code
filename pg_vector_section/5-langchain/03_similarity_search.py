from vectorstore import get_vectorstore


def basic_search(vectorstore, query: str, k: int = 3):
    """Basic similarity search"""
    print(f"\n🔍 Basic Search: '{query}'")
    print("-" * 50)

    results = vectorstore.similarity_search(query, k=k)

    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content}")
        print(f"   Metadata: {doc.metadata}")


def search_with_scores(vectorstore, query: str, k: int = 3):
    """Search with scores: PGVector returns the cosine distance"""
    print(f"\n🔍 Search with Scores: '{query}'")
    print("-" * 50)

    results = vectorstore.similarity_search_with_score(query, k=k)

    for i, (doc, distance) in enumerate(results, 1):
        print(f"{i}. Cosine distance: {distance:.4f} (lower is closer)")
        print(f"   {doc.page_content}")


def search_with_filter(vectorstore, query: str, filter_dict: dict, k: int = 3):
    """Search with metadata filter"""
    print(f"\n🔍 Filtered Search: '{query}'")
    print(f"   Filter: {filter_dict}")
    print("-" * 50)

    results = vectorstore.similarity_search(query, k=k, filter=filter_dict)

    if not results:
        print("   No results found")
        return

    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content}")
        print(f"   Metadata: {doc.metadata}")


def main():
    print("Connecting to vectorstore...")
    vectorstore = get_vectorstore()
    print("✅ Connected!")

    basic_search(vectorstore, "How does vector search work?")

    search_with_scores(vectorstore, "What is PostgreSQL?")
    search_with_scores(vectorstore, "How do I make retrieval results more relevant?")

    # Filters must use metadata values present in this collection
    search_with_filter(
        vectorstore, "How to improve performance?", filter_dict={"category": "retrieval"}
    )
    search_with_filter(
        vectorstore, "How to improve performance?", filter_dict={"category": "ml"}
    )
    search_with_filter(
        vectorstore, "What is an index?", filter_dict={"topic": {"$in": ["ivfflat", "filtering"]}}
    )

    print("\n✅ All searches complete!")


if __name__ == "__main__":
    main()

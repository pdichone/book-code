import re

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi

load_dotenv()

documents = [
    Document(
        page_content="Product SKU-7742X is our flagship router. It supports "
        "gigabit speeds and advanced QoS features.",
        metadata={"type": "product"},
    ),
    Document(
        page_content="For network connectivity issues, first check the "
        "ethernet cable and router status lights.",
        metadata={"type": "troubleshooting"},
    ),
    Document(
        page_content="Error code E_CONN_REFUSED indicates the server "
        "rejected the connection. Check firewall settings.",
        metadata={"type": "error"},
    ),
    Document(
        page_content="The authentication process requires valid credentials. "
        "Use OAuth2 for secure API access.",
        metadata={"type": "auth"},
    ),
    Document(
        page_content="Router configuration guide: Access the admin panel "
        "at 192.168.1.1 to modify settings.",
        metadata={"type": "config"},
    ),
    Document(
        page_content="WCAG 2.1 compliance requires all images to have "
        "alt text and sufficient color contrast.",
        metadata={"type": "compliance"},
    ),
]

# Vector retriever
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_documents(
    documents,
    embeddings,
    collection_name="hybrid_test",
)

vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# BM25 keyword retriever
def tokenize(text):
    # Lowercase, and keep letters, digits, underscores and hyphens together,
    # so that SKU-7742X and E_CONN_REFUSED stay single tokens.
    return re.findall(r"[\w-]+", text.lower())


bm25 = BM25Okapi([tokenize(doc.page_content) for doc in documents])


def bm25_search(query, k=3):
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(zip(scores, documents), key=lambda pair: pair[0], reverse=True)
    # A document that shares no term with the query scores 0: leave it out.
    return [doc for score, doc in ranked[:k] if score > 0]


# Weighted reciprocal rank fusion
def hybrid_retrieve(query, searches, weights, k=3, rrf_k=60):
    """Combine ranked results with weighted Reciprocal Rank Fusion."""
    doc_scores = {}  # page_content -> (score, doc)

    for search, weight in zip(searches, weights):
        results = search(query)
        for rank, doc in enumerate(results, start=1):
            key = doc.page_content
            rrf_score = weight / (rank + rrf_k)
            if key in doc_scores:
                doc_scores[key] = (doc_scores[key][0] + rrf_score, doc)
            else:
                doc_scores[key] = (rrf_score, doc)

    sorted_docs = sorted(doc_scores.values(), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in sorted_docs[:k]]


def show(name, query, results):
    print(f'\n{name} - Query: "{query}"')
    if not results:
        print("  (no matches)")
    for i, doc in enumerate(results, 1):
        print(f"  {i}. [{doc.metadata['type']}] {doc.page_content[:70]}...")


test_queries = [
    "SKU-7742X specifications",
    "E_CONN_REFUSED error",
    "How do I authenticate?",
    "WCAG compliance",
    "router configuration",
]

for query in test_queries:
    print("=" * 60)
    show("VECTOR", query, vector_retriever.invoke(query))
    show("BM25", query, bm25_search(query))
    hybrid_results = hybrid_retrieve(
        query,
        searches=[bm25_search, vector_retriever.invoke],
        weights=[0.5, 0.5],
    )
    show("HYBRID", query, hybrid_results)

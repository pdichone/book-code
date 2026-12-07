import math
import re
import statistics

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

document = """# Authentication Guide

## OAuth2 Authentication
To authenticate with our API, you need OAuth2 credentials.
First, obtain a client_id and client_secret from your dashboard.
Send a POST request to /oauth/token with your credentials to receive an access token.

# Rate Limiting

## Limits
Each user is limited to 1000 requests per hour.
If you exceed this limit, the API will return a 429 status code.

# Error Handling

## Error Format
All errors return a standard JSON format.
The 'code' field contains a machine-readable error code.
The 'message' field contains a human-readable description.
Always check the HTTP status code first, then parse the error body.

# Webhooks

## Configuration
Configure webhooks in your dashboard settings.
We support HTTP and HTTPS endpoints.
Webhook payloads are signed with HMAC-SHA256.
Verify signatures to ensure authenticity.
"""

test_queries = [
    "How do I authenticate with OAuth2?",
    "What happens when I hit the rate limit?",
    "How are webhooks secured?",
    "What format are errors returned in?",
]

# Recursive splitting
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " "],
    keep_separator="end",
)

recursive_chunks = recursive_splitter.split_text(document)


# Semantic splitting
def cosine_distance(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 1 - dot / norm


def semantic_split(text, embeddings, percentile=95, buffer_size=1):
    # 1. Split the text into sentences.
    sentences = re.split(r"(?<=[.?!])\s+", text.strip())
    if len(sentences) < 3:
        return [" ".join(sentences)]

    # 2. Embed each sentence together with its neighbors, for context.
    windows = [
        " ".join(sentences[max(0, i - buffer_size) : i + buffer_size + 1])
        for i in range(len(sentences))
    ]
    vectors = embeddings.embed_documents(windows)

    # 3. Measure how far the meaning moves between neighboring sentences.
    distances = [
        cosine_distance(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)
    ]

    # 4. Break wherever the distance is above the chosen percentile.
    threshold = statistics.quantiles(distances, n=100, method="inclusive")[percentile - 1]
    chunks, current = [], [sentences[0]]
    for sentence, distance in zip(sentences[1:], distances):
        if distance > threshold:
            chunks.append(" ".join(current))
            current = []
        current.append(sentence)
    chunks.append(" ".join(current))
    return chunks


embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

semantic_chunks = semantic_split(document, embeddings, percentile=90)

# Inspect the chunks
for name, chunks in [("RECURSIVE", recursive_chunks), ("SEMANTIC", semantic_chunks)]:
    print(f"===== {name}: {len(chunks)} chunks =====")
    for i, chunk in enumerate(chunks, 1):
        print(f"Chunk {i} ({len(chunk)} characters):")
        print(chunk)
        print()

# One vector store per set of chunks
recursive_vectorstore = Chroma.from_texts(
    recursive_chunks,
    embeddings,
    collection_name="recursive_chunks",
)

semantic_vectorstore = Chroma.from_texts(
    semantic_chunks,
    embeddings,
    collection_name="semantic_chunks",
)


def test_retrieval(query, vectorstore, name):
    results = vectorstore.similarity_search(query, k=1)
    print(f'\n{name} - Query: "{query}"')
    print(f"Retrieved: {results[0].page_content[:150]}...")
    return results[0].page_content


for query in test_queries:
    print("=" * 60)
    recursive_result = test_retrieval(query, recursive_vectorstore, "RECURSIVE")
    semantic_result = test_retrieval(query, semantic_vectorstore, "SEMANTIC")

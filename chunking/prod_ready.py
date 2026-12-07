import math
import re
import statistics

from dotenv import load_dotenv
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


def smart_chunker(
    text: str,
    use_semantic: bool = True,
    fallback_chunk_size: int = 400,
) -> list[str]:
    """Semantic chunking first, with recursive chunking as the fallback."""
    if use_semantic:
        try:
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            chunks = semantic_split(text, embeddings, percentile=90)

            # Reject the result if any chunk is too large
            max_chunk_size = 2000
            if any(len(c) > max_chunk_size for c in chunks):
                print("Semantic chunk too large, using fallback")
                return _recursive_fallback(text, fallback_chunk_size)

            return chunks

        except Exception as e:
            print(f"Semantic chunking failed: {e}, using fallback")
            return _recursive_fallback(text, fallback_chunk_size)

    return _recursive_fallback(text, fallback_chunk_size)


def _recursive_fallback(text: str, chunk_size: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " "],
        keep_separator="end",
    )
    return splitter.split_text(text)


chunks = smart_chunker(document, use_semantic=True)
print(f"Created {len(chunks)} chunks")

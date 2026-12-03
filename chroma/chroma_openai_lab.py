import os

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=openai_api_key,
    model_name="text-embedding-3-small",
)

chroma_client = chromadb.PersistentClient(
    path="./db/chroma_openai_lab"
)

collection = chroma_client.get_or_create_collection(
    "my_story",
    embedding_function=openai_ef,
)

documents = [
    {"id": "doc1", "text": "Hello, world!"},
    {"id": "doc2", "text": "How are you today?"},
    {"id": "doc3", "text": "Goodbye, see you later!"},
    {
        "id": "doc4",
        "text": (
            "Microsoft is a technology company founded by "
            "Bill Gates and Paul Allen in 1975."
        ),
    },
    {
        "id": "doc8",
        "text": (
            "Natural Language Processing (NLP) is a branch of AI "
            "that helps computers understand, interpret, and "
            "respond to human language."
        ),
    },
    {
        "id": "doc12",
        "text": (
            "The Turing Test, proposed by Alan Turing, is a "
            "measure of a machine's ability to exhibit intelligent "
            "behavior equivalent to, or indistinguishable from, "
            "that of a human."
        ),
    },
]

for doc in documents:
    collection.upsert(
        ids=[doc["id"]],
        documents=[doc["text"]],
    )

query_text = "find document related to technology company"

results = collection.query(
    query_texts=[query_text],
    n_results=3,
)

for idx, document in enumerate(results["documents"][0]):
    doc_id = results["ids"][0][idx]
    distance = results["distances"][0][idx]

    print(f"For the query: {query_text},")
    print(
        f"Found similar document: {document} "
        f"(ID: {doc_id}, Distance: {distance})"
    )

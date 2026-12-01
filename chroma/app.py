import chromadb
from chromadb.utils import embedding_functions

client = chromadb.Client()
collection_name = "test_collection"

default_ef = embedding_functions.DefaultEmbeddingFunction()

collection = client.get_or_create_collection(
    collection_name,
    embedding_function=default_ef,
)

documents = [
    {"id": "doc1", "text": "Hello, world!"},
    {"id": "doc2", "text": "How are you today?"},
    {"id": "doc3", "text": "Goodbye, see you later!"},
]

for doc in documents:
    collection.upsert(
        ids=[doc["id"]],
        documents=[doc["text"]],
    )

query_text = "Are you good today?"

results = collection.query(
    query_texts=[query_text],
    n_results=2,
)

for idx, document in enumerate(results["documents"][0]):
    doc_id = results["ids"][0][idx]
    distance = results["distances"][0][idx]
    print(
        f"For the query: {query_text}\n"
        f"Found similar document: {document} (ID: {doc_id}, Distance: {distance})"
    )

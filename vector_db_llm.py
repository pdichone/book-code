import os
from dotenv import load_dotenv
import chromadb
from openai import OpenAI
from chromadb.utils import embedding_functions

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")
if not openai_key:
    raise RuntimeError("Set OPENAI_API_KEY in the environment or .env file")

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=openai_key, model_name="text-embedding-3-small"
)

chroma_client = chromadb.PersistentClient(path="./db/chroma_persistent_storage")
collection_name = "document_qa_collection"

collection = chroma_client.get_or_create_collection(
    name=collection_name, embedding_function=openai_ef
)


def load_documents_from_directory(directory_path):
    print(f"===== Loading documents from {directory_path} =====")
    documents = []

    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            with open(
                os.path.join(directory_path, filename), "r", encoding="utf-8"
            ) as file:
                documents.append({"id": filename, "text": file.read()})

    return documents


def split_text(text, chunk_size=1000, chunk_overlap=20):
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - chunk_overlap

    return chunks


directory_path = "./data/news_articles"
if not os.path.isdir(directory_path):
    raise FileNotFoundError(f"Document directory not found: {directory_path}")

documents = load_documents_from_directory(directory_path)
print(f"Loaded {len(documents)} documents")

chunked_documents = []
for doc in documents:
    chunks = split_text(doc["text"])
    print("==== Splitting docs into chunks ====")
    for i, chunk in enumerate(chunks):
        chunked_documents.append({"id": f"{doc['id']}_{i}", "text": chunk})

client = OpenAI()

def get_openai_embedding(text):
    response = client.embeddings.create(input=text, model="text-embedding-3-small")
    embedding = response.data[0].embedding
    print("===== Generating embeddings... =====")
    return embedding

# First run only: index the articles. On later runs, comment out the loading
# and splitting code above and the two loops below (keep client = OpenAI()).
for doc in chunked_documents:
    print("===== Generating embeddings... =====")
    doc["embedding"] = get_openai_embedding(doc["text"])

for doc in chunked_documents:
    print("===== Inserting chunks into db... =====")
    collection.upsert(
        ids=[doc["id"]],
        documents=[doc["text"]],
        embeddings=[doc["embedding"]]
    )


def query_documents(question, n_results=2):
    results = collection.query(query_texts=[question], n_results=n_results)

    # Extract the relevant chunks
    relevant_chunks = [doc for sublist in results["documents"] for doc in sublist]
    print("==== Returning relevant chunks ====")
    return relevant_chunks


def generate_response(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)
    prompt = (
        "You are an assistant for question-answering tasks. Use the following pieces of "
        "retrieved context to answer the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the answer concise."
        "\n\nContext:\n" + context + "\n\nQuestion:\n"
    )

    response = client.responses.create(
        model="gpt-6-luna",
        reasoning={"effort": "none"},
        input=[
            {
                "role": "system",
                "content": prompt,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    )

    return response


question = "Which company did Databricks acquire?"
relevant_chunks = query_documents(question)
answer = generate_response(question, relevant_chunks)

print(answer.output_text)

import chromadb

client = chromadb.Client()

collection = client.create_collection(name="setup_check")

collection.add(
    ids=["doc1", "doc2"],
    documents=[
        "Paris is the capital of France.",
        "Bananas are a good source of potassium.",
    ],
)

results = collection.query(
    query_texts=["What is the capital city of France?"],
    n_results=1,
)

print(results["documents"][0][0])

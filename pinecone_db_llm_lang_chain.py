import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

load_dotenv()


def load_documents(directory_path):
    documents = []
    for path in sorted(Path(directory_path).glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        documents.append(Document(page_content=text, metadata={"source": str(path)}))
    return documents


document = load_documents("./data/news_articles")

text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n"],
    chunk_size=1000,
    chunk_overlap=200,
)

documents = text_splitter.split_documents(document)
print(f"Number of passages: {len(documents)}")

embedding = OpenAIEmbeddings(model="text-embedding-3-small")

pinecone_key = os.getenv("PINECONE_API_KEY")
pc = Pinecone(api_key=pinecone_key)
index_name = "news-articles"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        ),
    )

index = pc.Index(index_name)

# Embed the passages and write them with stable IDs, so a rerun
# overwrites the same records instead of adding copies
vectors = embedding.embed_documents([doc.page_content for doc in documents])

records = [
    {
        "id": f"chunk_{i}",
        "values": vector,
        "metadata": {"text": doc.page_content, "source": doc.metadata["source"]},
    }
    for i, (doc, vector) in enumerate(zip(documents, vectors))
]

for start in range(0, len(records), 100):
    index.upsert(vectors=records[start : start + 100])

# Writes become searchable after a short delay: wait until all are counted
while index.describe_index_stats().total_vector_count < len(records):
    time.sleep(1)
print(f"Vectors in {index_name}: {index.describe_index_stats().total_vector_count}")


def search(query, k=4):
    results = index.query(
        vector=embedding.embed_query(query),
        top_k=k,
        include_metadata=True,
    )
    return [
        Document(
            page_content=match.metadata["text"],
            metadata={"source": match.metadata["source"], "score": match.score},
        )
        for match in results.matches
    ]


query = "tell me about writers strike"
docs = search(query, k=2)

if docs:
    for doc in docs:
        print(f"{doc.metadata['score']:.3f}  {doc.metadata['source']}")
    print(docs[0].page_content)
else:
    print("No documents found.")

# RAG chain
retriever = RunnableLambda(search)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


model = init_chat_model("gpt-6-luna", reasoning_effort="none")

system_prompt = """You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, say that you don't know.
Use three sentences maximum and keep the answer concise.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{question}"),
    ]
)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

for question in ["tell me about databricks news.", "What is the writers' strike about?"]:
    print(f"\n==== {question} ====")
    print(rag_chain.invoke(question))

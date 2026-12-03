from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

model = init_chat_model("gpt-6-luna", reasoning_effort="none")


def load_documents(directory_path):
    documents = []
    for path in sorted(Path(directory_path).glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        documents.append(Document(page_content=text, metadata={"source": str(path)}))
    return documents


documents = load_documents("./data/news_articles")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = text_splitter.split_documents(documents)
print(len(texts))

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

persist_directory = "./db/chroma_db_real_world"

ids = [f"chunk_{i}" for i in range(len(texts))]

vectordb = Chroma.from_documents(
    documents=texts,
    embedding=embeddings,
    persist_directory=persist_directory,
    ids=ids,
)

retriever = vectordb.as_retriever()

res = retriever.invoke("Talk about Databricks news")
print(res)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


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

response = rag_chain.invoke("Talk about Databricks news")
print(response)

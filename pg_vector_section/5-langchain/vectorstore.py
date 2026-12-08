import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/postgres",
)

# langchain-postgres connects through psycopg 3, which SQLAlchemy selects
# with the postgresql+psycopg:// prefix
CONNECTION = DATABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

# A LangChain collection, stored in LangChain's own tables
# (langchain_pg_collection and langchain_pg_embedding), not the
# documents table from Chapter 8
COLLECTION_NAME = "documents"


def get_vectorstore():
    """Open the PGVector store, creating its tables on first use"""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=CONNECTION,
        use_jsonb=True,
    )

    return vectorstore

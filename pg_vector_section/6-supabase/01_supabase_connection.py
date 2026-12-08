import argparse
import os
import sys
from urllib.parse import urlparse

import psycopg
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

# Copy the Session pooler string from your project's Connect panel.
# Session pooler (works on IPv4 and IPv6 networks):
#   postgresql://postgres.[PROJECT-REF]:[PASSWORD]@aws-[N]-[REGION].pooler.supabase.com:5432/postgres
# Direct connection (IPv6 only, unless the project has the IPv4 add-on):
#   postgresql://postgres:[PASSWORD]@db.[PROJECT-REF].supabase.co:5432/postgres
SUPABASE_URL = os.getenv("SUPABASE_DATABASE_URL")

if not SUPABASE_URL:
    sys.exit(
        "SUPABASE_DATABASE_URL is not set. Add your project's connection "
        "string to the .env file (see Connect in the Supabase dashboard)."
    )

# langchain-postgres connects through psycopg 3
DATABASE_URL = SUPABASE_URL.replace("postgresql://", "postgresql+psycopg://", 1)

COLLECTION_NAME = "production_docs"


def connect_to_supabase():
    """Open a PGVector store on the Supabase database"""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
    )

    return vectorstore


def verify_connection(vectorstore, keep: bool = False):
    """Add a test document, search for it, and remove it unless keep is True"""
    test_doc = Document(
        page_content="This is a test document to verify Supabase connection.",
        metadata={"test": True},
    )

    try:
        ids = vectorstore.add_documents([test_doc], ids=["supabase-connection-test"])
        print(f"✅ Added test document: {ids[0]}")

        results = vectorstore.similarity_search("test document", k=1)
        if results:
            print(f"✅ Search works: {results[0].page_content}")

        if keep:
            print("📌 Test document kept: look for it in the Supabase Table Editor")
        else:
            vectorstore.delete(ids)
            print("✅ Cleanup complete")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--keep",
        action="store_true",
        help="keep the test document so you can inspect it in the dashboard",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Supabase pgvector Connection Test")
    print("=" * 60)
    print(f"\n🔗 Host: {urlparse(SUPABASE_URL).hostname}")

    # Check the connection first: if it fails inside PGVector, langchain-postgres
    # reports it as "Failed to create vector extension", which is misleading
    try:
        with psycopg.connect(SUPABASE_URL, connect_timeout=10) as conn:
            version = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
    except psycopg.OperationalError as e:
        print(f"\n❌ Could not connect: {e}")
        if "tenant/user" in str(e):
            print(
                "   The pooler does not recognize this project. Copy the Session "
                "pooler string from the Connect panel exactly: its host name "
                "depends on the project's region. A paused or restoring project "
                "also gives this error."
            )
        else:
            print(
                "   Check the password in SUPABASE_DATABASE_URL. If you copied the "
                "direct connection string and your network has no IPv6, use the "
                "Session pooler string from the Connect panel instead."
            )
        sys.exit(1)

    if version is None:
        sys.exit("❌ Connected, but the vector extension is not enabled in this database.")
    print(f"✅ Connected. pgvector {version[0]} is enabled.")

    vectorstore = connect_to_supabase()

    print("\n🧪 Running verification...")
    if verify_connection(vectorstore, keep=args.keep):
        print("\n✅ Supabase pgvector is ready!")
    else:
        print("\n❌ Verification failed - check your connection string")


if __name__ == "__main__":
    main()

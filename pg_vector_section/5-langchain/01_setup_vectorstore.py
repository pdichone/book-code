from vectorstore import COLLECTION_NAME, DATABASE_URL, get_vectorstore


def main():
    print("Creating PGVector vectorstore...")
    get_vectorstore()
    print("✅ Vectorstore ready!")

    print(f"\n📦 Collection: {COLLECTION_NAME}")
    print(f"🔗 Database: {DATABASE_URL.split('@')[-1]}")


if __name__ == "__main__":
    main()

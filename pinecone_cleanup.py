import os

from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# Deleting an index is permanent: it removes every record in it
for index_name in ["quickstart", "news-articles"]:
    if pc.has_index(index_name):
        pc.delete_index(index_name)
        print(f"Deleted {index_name}")
    else:
        print(f"{index_name} does not exist")

print("Remaining indexes:", [index_info["name"] for index_info in pc.list_indexes()])

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

response = client.embeddings.create(
    model="text-embedding-3-small",
    input="What is the capital of France?"
)

vector = response.data[0].embedding

print(f"Model: {response.model}")
print(f"Tokens processed: {response.usage.total_tokens}")
print(f"Vector length: {len(vector)}")
print(f"First five values: {vector[:5]}")

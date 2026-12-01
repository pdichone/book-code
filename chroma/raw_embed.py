import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=openai_api_key)

response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Your text string goes here",
)

print(response)
print(len(response.data[0].embedding))

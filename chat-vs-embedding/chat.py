from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

response = client.responses.create(
    model="gpt-6-luna",
    reasoning={"effort": "none"},
    input=[
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ]
)

print(response.output_text)

from openai import OpenAI

client = OpenAI()

response = client.responses.create(
    model="gpt-6-luna",
    input=[
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ]
)

print(response.output_text)

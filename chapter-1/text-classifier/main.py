from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).parent / ".env")

client = OpenAI()

response = client.responses.create(
    model="gpt-4o-mini", input="Write a one-sentence bedtime story about a unicorn."
)

print(response.output_text)
print(response.usage)

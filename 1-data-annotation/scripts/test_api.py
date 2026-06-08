from openai import OpenAI

client = OpenAI()

resp = client.responses.create(
    model="gpt-5.4",
    input="Reply with exactly: API is working."
)

print(resp.output_text)
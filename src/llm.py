from google import genai

from .config import GEMINI_API_KEY


prompt_format = """
Imagine that your only knowledge is this context.
Asnwer the question using only this context.
If no relevant info is mentioned in the context, tell.
Question: {}

Context:
{}
"""

client = genai.Client(api_key=GEMINI_API_KEY)


def ask_llm(q: str, context: str):
    prompt = prompt_format.format(q, context)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )

    return response.text

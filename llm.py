import time
from google.genai.errors import ServerError, ClientError
import os

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

load_dotenv()

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODEL = "gemini-3.5-flash-lite"



def generate(prompt, schema=None):
    """Send a prompt to Gemini with rate-limit protection."""

    config = {}

    if schema is not None:
        config = {
            "response_mime_type": "application/json",
            "response_schema": schema,
        }

    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=config,
            )

            # Respect the Free Tier request limit.
            time.sleep(5)

            if schema is not None:
                return schema.model_validate_json(response.text)

            return response.text

        except (ServerError, ClientError) as error:
            if error.code not in (429, 503) or attempt == 3:
                raise

            if error.code == 429:
                wait_seconds = 45
            else:
                wait_seconds = 5 * (2 ** attempt)

            print(
                f"Gemini rate limit/server issue. "
                f"Retrying in {wait_seconds} seconds..."
            )

            time.sleep(wait_seconds)

class Answer(BaseModel):
    answer: str
    citations: list[str]


ANSWER_PROMPT = """Answer the question using only the context.
Cite the chunk id of every chunk you used.
If the context does not contain the answer, reply exactly: I don't know."""


def answer_question(question, hits):
    """Generate an answer using retrieved chunks."""

    context = "\n\n".join(
        f"[{h['id']}] {h['text']}" for h in hits
    )

    return generate(
        f"{ANSWER_PROMPT}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}",
        schema=Answer,
    )

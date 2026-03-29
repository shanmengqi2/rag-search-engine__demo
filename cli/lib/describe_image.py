
from dotenv import load_dotenv
import os
from google.genai import types

MODEL = "gemma-3-27b-it"


def _get_genai_client():
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable not set")

    from google import genai

    return genai.Client(api_key=api_key)

def describe_image_command(image_path: str, query: str, mime_type: str) -> str:
    # open the image file to read it in binary mode ("rb"), and read the contents.
    with open(image_path, "rb") as f:
        image_data = f.read()
    
    system_prompt = """Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
- Synthesize visual and textual information
- Focus on movie-specific details (actors, scenes, style, etc.)
- Return only the rewritten query, without any additional commentary"""

    parts = [
    system_prompt,
    types.Part.from_bytes(data=image_data, mime_type=mime_type),
    query.strip(),
]

    client = _get_genai_client()
    response = client.models.generate_content(model=MODEL, contents=parts)

    print(f"Rewritten query: {response.text.strip()}")
    if response.usage_metadata is not None:
      print(f"Total tokens:    {response.usage_metadata.total_token_count}")
    
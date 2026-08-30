import os

from dotenv import load_dotenv
from google import genai


load_dotenv()


def get_gemini_client():
    """
    Create and return a configured Gemini client.
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing from the .env file."
        )

    return genai.Client(
        api_key=api_key
    )


def get_gemini_model():
    """
    Return the Gemini model configured
    in the environment.
    """

    model_name = os.getenv("GEMINI_MODEL")

    if not model_name:
        raise ValueError(
            "GEMINI_MODEL is missing from the .env file."
        )

    return model_name
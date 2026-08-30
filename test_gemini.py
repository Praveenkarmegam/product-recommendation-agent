import os
from dotenv import load_dotenv
from google import genai


# Load variables from .env
load_dotenv()


# Get API configuration
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")


# Validate configuration
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing from the .env file")

if not model_name:
    raise ValueError("GEMINI_MODEL is missing from the .env file")


# Create Gemini client
client = genai.Client(api_key=api_key)


# Send test request
response = client.models.generate_content(
    model=model_name,
    contents="Explain product recommendation systems in two simple sentences."
)


print(response.text)
import json

from src.gemini_client import (
    get_gemini_client,
    get_gemini_model
)


def clean_json_response(
    response_text: str
) -> str:
    """
    Remove Markdown JSON code fences
    if the model includes them.
    """

    response_text = response_text.strip()

    if response_text.startswith("```json"):
        response_text = response_text[
            len("```json"):
        ]

    elif response_text.startswith("```"):
        response_text = response_text[
            len("```"):
        ]

    if response_text.endswith("```"):
        response_text = response_text[:-3]

    return response_text.strip()


class PreferenceParser:
    """
    Uses Gemini to convert natural language
    user preferences into structured data.
    """

    def __init__(self):
        self.client = get_gemini_client()
        self.model_name = get_gemini_model()

    def parse(
        self,
        user_input: str,
        available_categories: list[str]
    ) -> dict:
        """
        Extract structured product preferences
        from natural language input.
        """

        available_categories_text = "\n".join(
            f"- {category}"
            for category in available_categories
        )

        prompt = f"""
You are a product preference extraction system.

Extract structured preferences from the user's request.

Return ONLY valid JSON.

Use exactly this structure:

{{
    "budget": number or null,
    "preferred_categories": [],
    "interests": [],
    "preferred_features": [],
    "avoid_features": []
}}

IMPORTANT CATEGORY RULE:

You may ONLY choose categories from the
following product catalogue categories:

{available_categories_text}

Do not invent new categories.

Rules:

1. Budget must be a number or null.
2. Do not invent preferences.
3. Extract only preferences explicitly stated
   or strongly implied by the user's request.
4. preferred_categories must contain only
   categories from the provided catalogue.
5. preferred_features should contain concrete
   product attributes such as wireless,
   portable, ergonomic, compact, etc.
6. If no information is available for a field,
   return an empty list or null.

User request:

{user_input}
"""

        response = (
            self.client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )
        )

        response_text = clean_json_response(
            response.text
        )

        try:
            preferences = json.loads(
                response_text
            )

        except json.JSONDecodeError as error:
            raise ValueError(
                "Gemini returned invalid JSON."
            ) from error

        return preferences

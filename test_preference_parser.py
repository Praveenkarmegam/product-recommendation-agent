import json

from src.data_loader import load_products
from src.preference_parser import PreferenceParser


products = load_products(
    "data/products.csv"
)


available_categories = (
    products["category"]
    .unique()
    .tolist()
)


parser = PreferenceParser()


user_input = """
I am a software developer who works remotely.
I spend many hours working on my laptop.
I travel frequently and listen to music.
I prefer wireless and portable technology.
My budget is around 5000 rupees.
"""


preferences = parser.parse(
    user_input=user_input,
    available_categories=available_categories
)


print(
    json.dumps(
        preferences,
        indent=4
    )
)
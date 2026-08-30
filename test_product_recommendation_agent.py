import json

from src.product_recommendation_agent import (
    ProductRecommendationAgent
)


agent = (
    ProductRecommendationAgent(
        product_file=(
            "data/products.csv"
        )
    )
)


user_input = """
I am a software developer who works remotely.

I spend many hours working on my laptop.

I travel frequently and listen to music.

I prefer wireless and portable technology.

My budget is around 5000 rupees.
"""


result = (
    agent.recommend(
        user_input=user_input,
        top_k=5
    )
)


print(
    json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )
)
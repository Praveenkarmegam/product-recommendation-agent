import json

from src.data_loader import load_products
from src.embedding_engine import EmbeddingEngine
from src.semantic_recommender import SemanticRecommender
from src.preference_parser import PreferenceParser
from src.hybrid_recommender import HybridRecommender


# Load products
products = load_products(
    "data/products.csv"
)


# Initialize embedding model
embedding_engine = EmbeddingEngine()


# Initialize semantic recommender
semantic_recommender = (
    SemanticRecommender(
        embedding_engine
    )
)


# Generate product embeddings
semantic_recommender.fit(
    products
)


# Parse user preferences
user_input = """
I am a software developer who works remotely.
I spend many hours working on my laptop.
I travel frequently and listen to music.
I prefer wireless and portable technology.
My budget is around 5000 rupees.
"""


preference_parser = (
    PreferenceParser()
)

available_categories = (
    products["category"]
    .unique()
    .tolist()
)


preferences = (
    preference_parser.parse(
        user_input=user_input,
        available_categories=available_categories
    )
)


print("\nExtracted Preferences:")

print(
    json.dumps(
        preferences,
        indent=4
    )
)


# Initialize hybrid recommender
hybrid_recommender = (
    HybridRecommender(
        semantic_recommender
    )
)


# Generate recommendations
recommendations = (
    hybrid_recommender.recommend(
        user_input=user_input,
        preferences=preferences,
        top_k=10
    )
)


print(
    "\nTop Hybrid Recommendations:\n"
)


for rank, (_, product) in enumerate(
    recommendations.iterrows(),
    start=1
):
    print(
        f"{rank}. {product['name']}"
    )

    print(
        f"   Price: ₹{product['price']}"
    )

    print(
        f"   Rating: {product['rating']}"
    )

    print(
        f"   Semantic Score: "
        f"{product['semantic_score']:.4f}"
    )

    print(
        f"   Feature Score: "
        f"{product['feature_score']:.2f}"
    )

    print(
        f"   Hybrid Score: "
        f"{product['hybrid_score']:.4f}"
    )
    

    print()
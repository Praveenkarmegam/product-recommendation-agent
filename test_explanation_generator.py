from src.data_loader import load_products
from src.embedding_engine import EmbeddingEngine
from src.semantic_recommender import SemanticRecommender
from src.preference_parser import PreferenceParser
from src.hybrid_recommender import HybridRecommender
from src.explanation_generator import ExplanationGenerator


# Load product catalogue
products = load_products(
    "data/products.csv"
)


# Extract available categories from catalogue
available_categories = (
    products["category"]
    .unique()
    .tolist()
)


# Initialize embedding engine
embedding_engine = (
    EmbeddingEngine()
)


# Initialize semantic recommender
semantic_recommender = (
    SemanticRecommender(
        embedding_engine
    )
)


# Create embeddings for products
semantic_recommender.fit(
    products
)


# Initialize preference parser
preference_parser = (
    PreferenceParser()
)


# Initialize hybrid recommender
hybrid_recommender = (
    HybridRecommender(
        semantic_recommender
    )
)


# Initialize explanation generator
explanation_generator = (
    ExplanationGenerator()
)


# Example cold-start user request
user_input = """
I am a software developer who works remotely.
I spend many hours working on my laptop.
I travel frequently and listen to music.
I prefer wireless and portable technology.
My budget is around 5000 rupees.
"""


# Parse user preferences
preferences = (
    preference_parser.parse(
        user_input=user_input,
        available_categories=available_categories
    )
)


# Generate recommendations
recommendations = (
    hybrid_recommender.recommend(
        user_input=user_input,
        preferences=preferences,
        top_k=3
    )
)


print("\n" + "=" * 60)
print("TOP PRODUCT RECOMMENDATIONS")
print("=" * 60 + "\n")


for index, (_, product) in enumerate(
    recommendations.iterrows(),
    start=1
):

    explanation = (
        explanation_generator.generate(
            user_input=user_input,
            preferences=preferences,
            product=product.to_dict()
        )
    )

    print(
        f"{index}. {product['name']}"
    )

    print(
        f"Category: "
        f"{product['category']}"
    )

    print(
        f"Price: ₹"
        f"{product['price']}"
    )

    print(
        f"Rating: "
        f"{product['rating']}"
    )

    print(
        f"Recommendation Score: "
        f"{product['hybrid_score']:.4f}"
    )

    print("\nWhy recommended:")

    print(
        explanation
    )

    print(
        "\n" + "-" * 60 + "\n"
    )
from src.data_loader import load_products
from src.embedding_engine import EmbeddingEngine
from src.semantic_recommender import SemanticRecommender


# Load product catalogue
products = load_products(
    "data/products.csv"
)


# Create embedding engine
embedding_engine = EmbeddingEngine()


# Create recommender
recommender = SemanticRecommender(
    embedding_engine
)


# Generate product embeddings
print(
    "\nCreating product embeddings..."
)

recommender.fit(
    products
)


# Example user preference
user_preference = """
I am a software developer who works remotely.
I spend many hours working on my laptop.
I travel frequently and listen to music.
I prefer wireless and portable technology.
"""


# Get recommendations
recommendations = recommender.recommend(
    user_preference=user_preference,
    top_k=10
)


print(
    "\nTop Product Recommendations:\n"
)


for rank, (_, product) in enumerate(
    recommendations.iterrows(),
    start=1
):
    print(
        f"{rank}. {product['name']}"
    )

    print(
        f"   Category: {product['category']}"
    )

    print(
        f"   Semantic Score: "
        f"{product['semantic_score']:.4f}"
    )

    print()
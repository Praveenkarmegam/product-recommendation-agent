from src.embedding_engine import EmbeddingEngine
from src.category_matcher import CategoryMatcher


embedding_engine = EmbeddingEngine()

matcher = CategoryMatcher(
    embedding_engine
)


product_categories = [
    "Audio",
    "Computer Accessories",
    "Smart Devices",
    "Home Office",
    "Gaming"
]


preferred_categories = [
    "audio",
    "tech accessories",
    "laptop accessories"
]


scores = matcher.get_category_scores(
    product_categories,
    preferred_categories
)


for category, score in zip(
    product_categories,
    scores
):
    print(
        f"{category}: {score:.4f}"
    )
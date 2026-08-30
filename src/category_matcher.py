from sklearn.metrics.pairwise import cosine_similarity

from src.embedding_engine import EmbeddingEngine


class CategoryMatcher:
    """
    Matches user preferred categories
    against product categories using
    semantic similarity.
    """

    def __init__(
        self,
        embedding_engine: EmbeddingEngine
    ):
        self.embedding_engine = (
            embedding_engine
        )

    def get_category_scores(
        self,
        product_categories: list[str],
        preferred_categories: list[str]
    ) -> list[float]:
        """
        For each product category, compare it
        against every preferred category and
        use the strongest semantic match.
        """

        if not preferred_categories:
            return [
                1.0
                for _ in product_categories
            ]

        preferred_embeddings = (
            self.embedding_engine.encode(
                preferred_categories
            )
        )

        category_embeddings = (
            self.embedding_engine.encode(
                product_categories
            )
        )

        similarity_matrix = (
            cosine_similarity(
                category_embeddings,
                preferred_embeddings
            )
        )

        scores = (
            similarity_matrix.max(
                axis=1
            )
        )

        return scores.tolist()
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.embedding_engine import EmbeddingEngine
from src.product_features import build_product_texts


class SemanticRecommender:
    """
    Recommends products based on semantic similarity
    between user preferences and product descriptions.
    """

    def __init__(
        self,
        embedding_engine: EmbeddingEngine
    ):
        self.embedding_engine = embedding_engine

        self.products = None
        self.product_embeddings = None

    def fit(
        self,
        products: pd.DataFrame
    ):
        """
        Create embeddings for all products.

        This should be called once when the
        recommendation system starts.
        """

        self.products = products.copy()

        product_texts = build_product_texts(
            self.products
        )

        self.product_embeddings = (
            self.embedding_engine.encode(
                product_texts
            )
        )

    def recommend(
        self,
        user_preference: str,
        top_k: int = 5
    ) -> pd.DataFrame:
        """
        Recommend the top products based on
        semantic similarity.
        """

        if self.products is None:
            raise ValueError(
                "Recommender has not been fitted. "
                "Call fit() first."
            )

        user_embedding = (
            self.embedding_engine.encode_single(
                user_preference
            )
        )

        similarity_scores = cosine_similarity(
            [user_embedding],
            self.product_embeddings
        )[0]

        results = self.products.copy()

        results["semantic_score"] = (
            similarity_scores
        )

        results = results.sort_values(
            by="semantic_score",
            ascending=False
        )

        return results.head(top_k)
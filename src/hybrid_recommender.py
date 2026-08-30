import pandas as pd

from src.semantic_recommender import SemanticRecommender
from src.candidate_filter import CandidateFilter


class HybridRecommender:
    """
    Hybrid recommendation engine.

    Hard constraints:
    - Budget
    - Preferred categories
    - Avoided features

    Ranking signals:
    - Semantic relevance
    - Explicit feature matching
    - Product rating
    """

    def __init__(
        self,
        semantic_recommender: SemanticRecommender
    ):
        self.semantic_recommender = semantic_recommender

        self.candidate_filter = CandidateFilter()


    def calculate_feature_score(
        self,
        product: pd.Series,
        preferred_features: list[str]
    ) -> float:
        """
        Calculate the percentage of explicit
        preferred features matched by a product.
        """

        if not preferred_features:
            return 1.0

        product_text = (
            f"{product['name']} "
            f"{product['category']} "
            f"{product['tags']} "
            f"{product['description']}"
        ).lower()

        matches = sum(
            feature.lower() in product_text
            for feature in preferred_features
        )

        return matches / len(preferred_features)


    def calculate_rating_score(
        self,
        rating: float
    ) -> float:
        """
        Normalize product rating
        from 0-5 to 0-1.
        """

        return rating / 5


    def recommend(
        self,
        user_input: str,
        preferences: dict,
        top_k: int = 5
    ) -> pd.DataFrame:
        """
        Generate ranked product recommendations.
        """

        # STEP 1:
        # Get semantic similarity scores
        # for all catalogue products.

        semantic_results = (
            self.semantic_recommender.recommend(
                user_preference=user_input,
                top_k=len(
                    self.semantic_recommender.products
                )
            )
        )

        results = semantic_results.copy()


        # STEP 2:
        # Apply hard constraints.

        results = self.candidate_filter.apply(
            results,
            preferences
        )


        # Stop safely if no candidates remain.

        if results.empty:
            return results


        # STEP 3:
        # Calculate explicit feature match.

        preferred_features = preferences.get(
            "preferred_features",
            []
        )

        results["feature_score"] = (
            results.apply(
                lambda product:
                self.calculate_feature_score(
                    product,
                    preferred_features
                ),
                axis=1
            )
        )


        # STEP 4:
        # Normalize rating.

        results["rating_score"] = (
            results["rating"].apply(
                self.calculate_rating_score
            )
        )


        # STEP 5:
        # Final hybrid ranking score.

        results["hybrid_score"] = (
            0.65 * results["semantic_score"]
            + 0.25 * results["feature_score"]
            + 0.10 * results["rating_score"]
        )


        # STEP 6:
        # Sort from highest relevance
        # to lowest relevance.

        results = results.sort_values(
            by="hybrid_score",
            ascending=False
        )


        return results.head(top_k)
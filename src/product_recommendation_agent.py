from src.data_loader import load_products
from src.embedding_engine import EmbeddingEngine
from src.semantic_recommender import SemanticRecommender
from src.preference_parser import PreferenceParser
from src.hybrid_recommender import HybridRecommender
from src.explanation_generator import ExplanationGenerator


class ProductRecommendationAgent:
    """
    End-to-end AI Product Recommendation Agent.

    Pipeline:
    1. Load product catalogue.
    2. Extract structured user preferences.
    3. Generate semantic similarity scores.
    4. Apply hybrid recommendation scoring.
    5. Generate grounded explanations.
    """

    def __init__(self, product_file: str):
        """
        Initialize the complete recommendation agent.
        """

        print("Loading product catalogue...")

        self.products = load_products(
            product_file
        )

        print("Loading AI embedding model...")

        self.embedding_engine = EmbeddingEngine()

        print("Initializing semantic recommender...")

        self.semantic_recommender = SemanticRecommender(
            self.embedding_engine
        )

        print("Creating product embeddings...")

        self.semantic_recommender.fit(
            self.products
        )

        print("Initializing preference parser...")

        self.preference_parser = PreferenceParser()

        print("Initializing hybrid recommender...")

        self.hybrid_recommender = HybridRecommender(
            self.semantic_recommender
        )

        print("Initializing explanation generator...")

        self.explanation_generator = ExplanationGenerator()

        self.available_categories = (
            self.products["category"]
            .unique()
            .tolist()
        )

        print("Agent initialized successfully!\n")


    def recommend(
        self,
        user_input: str,
        top_k: int = 5
    ) -> dict:
        """
        Run the complete recommendation pipeline.
        """

        if not user_input or not user_input.strip():
            raise ValueError(
                "User input cannot be empty."
            )

        # --------------------------------------------------
        # STEP 1: Extract user preferences using Gemini
        # --------------------------------------------------

        preferences = self.preference_parser.parse(
            user_input=user_input,
            available_categories=self.available_categories
        )

        # --------------------------------------------------
        # STEP 2: Generate hybrid recommendations
        # --------------------------------------------------

        recommendations = (
            self.hybrid_recommender.recommend(
                user_input=user_input,
                preferences=preferences,
                top_k=top_k
            )
        )

        # --------------------------------------------------
        # STEP 3: Generate grounded explanations
        # --------------------------------------------------

        results = []

        for rank, (_, product) in enumerate(
            recommendations.iterrows(),
            start=1
        ):

            product_data = product.to_dict()

            explanation = (
                self.explanation_generator.generate(
                    preferences=preferences,
                    product=product_data
                )
            )

            result = {

                "rank": rank,

                "product_id":
                    product_data["product_id"],

                "name":
                    product_data["name"],

                "category":
                    product_data["category"],

                "brand":
                    product_data["brand"],

                "price":
                    int(product_data["price"]),

                "rating":
                    float(product_data["rating"]),

                "recommendation_score":
                    round(
                        float(
                            product_data["hybrid_score"]
                        ),
                        4
                    ),

                "semantic_score":
                    round(
                        float(
                            product_data["semantic_score"]
                        ),
                        4
                    ),

                "feature_score":
                    round(
                        float(
                            product_data["feature_score"]
                        ),
                        4
                    ),

                "explanation":
                    explanation
            }

            results.append(result)

        # --------------------------------------------------
        # FINAL AGENT OUTPUT
        # --------------------------------------------------

        return {

            "user_input":
                user_input,

            "extracted_preferences":
                preferences,

            "recommendations":
                results
        }
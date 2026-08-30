import json

from src.gemini_client import (
    get_gemini_client,
    get_gemini_model
)


class ExplanationGenerator:
    """
    Generates grounded explanations for product recommendations.

    Explanations are created using actual product attributes
    and extracted user preferences.

    No additional LLM API calls are required.
    """


    def generate(
        self,
        preferences: dict,
        product: dict
    ) -> str:
        """
        Generate a recommendation explanation.
        """

        reasons = []

        product_name = product.get(
            "name",
            "This product"
        )

        category = product.get(
            "category",
            ""
        )

        price = product.get(
            "price",
            0
        )

        tags = str(
            product.get(
                "tags",
                ""
            )
        ).lower()

        description = str(
            product.get(
                "description",
                ""
            )
        )

        # -----------------------------------------
        # 1. Preferred category match
        # -----------------------------------------

        preferred_categories = preferences.get(
            "preferred_categories",
            []
        )

        if category in preferred_categories:

            reasons.append(
                f"It belongs to your preferred {category} category"
            )

        # -----------------------------------------
        # 2. Feature matches
        # -----------------------------------------

        preferred_features = preferences.get(
            "preferred_features",
            []
        )

        matched_features = []

        for feature in preferred_features:

            feature_lower = feature.lower()

            if (
                feature_lower in tags
                or feature_lower in description.lower()
                or feature_lower in product_name.lower()
            ):

                matched_features.append(
                    feature
                )

        if matched_features:

            feature_text = ", ".join(
                matched_features
            )

            reasons.append(
                f"it matches your preference for {feature_text}"
            )

        # -----------------------------------------
        # 3. Budget match
        # -----------------------------------------

        budget = preferences.get(
            "budget"
        )

        if budget is not None:

            if price <= budget:

                reasons.append(
                    f"it fits within your ₹{budget} budget at ₹{price}"
                )

        # -----------------------------------------
        # 4. Interest matches
        # -----------------------------------------

        interests = preferences.get(
            "interests",
            []
        )

        matched_interests = []

        searchable_text = (
            product_name
            + " "
            + tags
            + " "
            + description
        ).lower()

        for interest in interests:

            interest_lower = interest.lower()

            if interest_lower in searchable_text:

                matched_interests.append(
                    interest
                )

        if matched_interests:

            interest_text = ", ".join(
                matched_interests[:2]
            )

            reasons.append(
                f"it supports your interest in {interest_text}"
            )

        # -----------------------------------------
        # 5. Fallback explanation
        # -----------------------------------------

        if not reasons:

            reasons.append(
                f"it is relevant to your stated needs and preferences"
            )

        # -----------------------------------------
        # Build final explanation
        # -----------------------------------------

        explanation = (
            f"{product_name} is recommended because "
            + "; ".join(reasons)
            + "."
        )

        return explanation
import pandas as pd


class CandidateFilter:
    """
    Filters products before final ranking.

    Applies:
    - Budget constraints
    - Preferred category constraints
    - Avoided feature constraints
    """

    def filter_by_budget(
        self,
        products: pd.DataFrame,
        budget: float | None
    ) -> pd.DataFrame:
        """
        Keep products within the user's budget.
        """

        if budget is None:
            return products.copy()

        return products[
            products["price"] <= budget
        ].copy()

    def filter_by_categories(
        self,
        products: pd.DataFrame,
        preferred_categories: list[str]
    ) -> pd.DataFrame:
        """
        Keep products from the user's
        preferred catalogue categories.
        """

        if not preferred_categories:
            return products.copy()

        filtered_products = products[
            products["category"].isin(
                preferred_categories
            )
        ].copy()

        # Fallback:
        # Do not return an empty catalogue.
        if len(filtered_products) == 0:
            return products.copy()

        return filtered_products

    def filter_avoided_features(
        self,
        products: pd.DataFrame,
        avoid_features: list[str]
    ) -> pd.DataFrame:
        """
        Remove products containing features
        the user explicitly wants to avoid.
        """

        if not avoid_features:
            return products.copy()

        def contains_avoided_feature(
            product: pd.Series
        ) -> bool:

            product_text = (
                f"{product['name']} "
                f"{product['category']} "
                f"{product['tags']} "
                f"{product['description']}"
            ).lower()

            return any(
                feature.lower() in product_text
                for feature in avoid_features
            )

        mask = products.apply(
            lambda product:
            not contains_avoided_feature(
                product
            ),
            axis=1
        )

        return products[
            mask
        ].copy()

    def apply(
        self,
        products: pd.DataFrame,
        preferences: dict
    ) -> pd.DataFrame:
        """
        Apply all candidate filters.
        """

        budget = preferences.get(
            "budget"
        )

        preferred_categories = preferences.get(
            "preferred_categories",
            []
        )

        avoid_features = preferences.get(
            "avoid_features",
            []
        )

        filtered_products = (
            self.filter_by_budget(
                products,
                budget
            )
        )

        filtered_products = (
            self.filter_by_categories(
                filtered_products,
                preferred_categories
            )
        )

        filtered_products = (
            self.filter_avoided_features(
                filtered_products,
                avoid_features
            )
        )

        return filtered_products
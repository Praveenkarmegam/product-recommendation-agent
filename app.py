import json

from src.product_recommendation_agent import (
    ProductRecommendationAgent
)


def print_recommendations(result: dict):
    """
    Display recommendations in a readable format.
    """

    print("\n" + "=" * 70)

    print(
        "EXTRACTED USER PREFERENCES"
    )

    print("=" * 70)

    print(
        json.dumps(
            result["extracted_preferences"],
            indent=4,
            ensure_ascii=False
        )
    )


    print("\n" + "=" * 70)

    print(
        "TOP PRODUCT RECOMMENDATIONS"
    )

    print("=" * 70)


    for product in result[
        "recommendations"
    ]:

        print(
            f"\n#{product['rank']} "
            f"{product['name']}"
        )

        print(
            f"Category: "
            f"{product['category']}"
        )

        print(
            f"Brand: "
            f"{product['brand']}"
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
            f"{product['recommendation_score']}"
        )

        print(
            "\nWhy recommended:"
        )

        print(
            product["explanation"]
        )

        print(
            "\n" + "-" * 70
        )


def main():

    print("\n" + "=" * 70)

    print(
        "AI PRODUCT RECOMMENDATION AGENT"
    )

    print("=" * 70)

    print(
        "\nInitializing agent..."
    )


    agent = (
        ProductRecommendationAgent(
            product_file=(
                "data/products.csv"
            )
        )
    )


    print(
        "Tell me what kind of products "
        "you are looking for."
    )

    print(
        "Include your interests, budget, "
        "preferences, and requirements."
    )


    while True:

        print(
            "\nType 'exit' to quit."
        )

        print(
            "-" * 70
        )


        user_input = input(
            "\nYour preferences:\n> "
        ).strip()


        if user_input.lower() in [
            "exit",
            "quit"
        ]:

            print(
                "\nThank you for using the "
                "Product Recommendation Agent!"
            )

            break


        if not user_input:

            print(
                "\nPlease enter your preferences."
            )

            continue


        try:

            print(
                "\nAnalyzing your preferences..."
            )


            result = (
                agent.recommend(
                    user_input=user_input,
                    top_k=5
                )
            )


            print_recommendations(
                result
            )


        except Exception as error:

            print(
                "\nAn error occurred:"
            )

            print(
                error
            )


if __name__ == "__main__":

    main()
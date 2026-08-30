import pandas as pd


REQUIRED_COLUMNS = [
    "product_id",
    "name",
    "category",
    "price",
    "brand",
    "rating",
    "tags",
    "description"
]


def load_products(file_path: str) -> pd.DataFrame:
    """
    Load and validate the product catalogue.
    """

    products = pd.read_csv(file_path)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in products.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if products.empty:
        raise ValueError(
            "Product catalogue is empty."
        )

    if products["product_id"].duplicated().any():
        raise ValueError(
            "Duplicate product IDs found."
        )

    # Convert numerical columns explicitly
    try:
        products["price"] = pd.to_numeric(
            products["price"],
            errors="raise"
        )

        products["rating"] = pd.to_numeric(
            products["rating"],
            errors="raise"
        )

    except ValueError as error:
        raise ValueError(
            "Price or rating contains invalid numeric values."
        ) from error

    if (products["price"] <= 0).any():
        raise ValueError(
            "All product prices must be greater than 0."
        )

    if ((products["rating"] < 0) | (products["rating"] > 5)).any():
        raise ValueError(
            "Product ratings must be between 0 and 5."
        )

    return products
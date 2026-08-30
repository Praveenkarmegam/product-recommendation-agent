import pandas as pd


def build_product_text(product: pd.Series) -> str:
    """
    Convert structured product information into a
    semantic text representation for embedding.
    """

    return f"""
Product Name: {product['name']}
Category: {product['category']}
Brand: {product['brand']}
Features: {product['tags']}
Description: {product['description']}
""".strip()


def build_product_texts(products: pd.DataFrame) -> list[str]:
    """
    Build semantic text representations for all products.
    """

    return [
        build_product_text(product)
        for _, product in products.iterrows()
    ]
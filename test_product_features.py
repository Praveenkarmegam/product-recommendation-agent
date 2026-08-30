from src.data_loader import load_products
from src.product_features import build_product_texts


products = load_products(
    "data/products.csv"
)


product_texts = build_product_texts(
    products
)


print(
    "First Product Representation:\n"
)


print(product_texts[0])
from src.embedding_engine import EmbeddingEngine


embedding_engine = EmbeddingEngine()


texts = [
    "I work remotely and need productivity tools.",
    "Wireless headphones designed for remote work and travel."
]


embeddings = embedding_engine.encode(
    texts
)


print("\nNumber of embeddings:")
print(len(embeddings))


print("\nEmbedding shape:")
print(embeddings.shape)


print("\nFirst 10 values of first embedding:")
print(embeddings[0][:10])
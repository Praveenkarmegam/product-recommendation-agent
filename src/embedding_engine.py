from sentence_transformers import SentenceTransformer


class EmbeddingEngine:
    """
    Handles semantic text embeddings using
    a Sentence Transformer model.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        print(
            f"Loading embedding model: {model_name}"
        )

        self.model = SentenceTransformer(
            model_name
        )

    def encode(
        self,
        texts: list[str]
    ):
        """
        Convert a list of texts into embeddings.
        """

        return self.model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )

    def encode_single(
        self,
        text: str
    ):
        """
        Convert one text into an embedding.
        """

        return self.model.encode(
            text,
            convert_to_numpy=True
        )
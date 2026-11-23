import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    Converts text into numerical embeddings
    using a pretrained Sentence Transformer.
    """

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(model_name)

    def encode_documents(self, texts):
        """
        Convert multiple document chunks into vectors.
        """

        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query):
        """
        Convert one user question into a vector.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return np.asarray(embedding, dtype=np.float32)

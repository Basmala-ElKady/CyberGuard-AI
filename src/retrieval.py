import numpy as np

from src.similarity import cosine_similarity


def retrieve_top_k(query_embedding, document_embeddings, chunks, top_k=3):
    """
    Retrieve the most relevant document chunks for a query.

    Args:
        query_embedding: 1D query embedding.
        document_embeddings: 2D array of document embeddings.
        chunks: List of document chunk dictionaries.
        top_k: Maximum number of chunks to retrieve.

    Returns:
        List of copied chunk dictionaries, sorted by similarity.
        Each result includes a similarity_score field.
    """

    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
        raise ValueError("top_k must be a positive integer.")

    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not isinstance(chunks, list):
        raise ValueError("Chunks must be provided as a list.")

    embeddings = np.asarray(document_embeddings)

    if embeddings.ndim != 2:
        raise ValueError("Document embeddings must be a 2D array.")

    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            "The number of chunks must match the number of document embeddings."
        )

    if not chunks:
        return []

    scores = cosine_similarity(query_embedding, embeddings)

    ranked_indices = np.argsort(-scores, kind="stable")[:top_k]

    results = []

    for index in ranked_indices:
        result = dict(chunks[int(index)])
        result["similarity_score"] = float(scores[index])
        results.append(result)

    return results

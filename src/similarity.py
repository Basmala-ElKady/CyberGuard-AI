import numpy as np


def cosine_similarity(query_embedding, document_embeddings):
    """
    Calculate cosine similarity between one query vector
    and multiple document vectors.
    """

    query = np.asarray(query_embedding, dtype=np.float32)
    documents = np.asarray(document_embeddings, dtype=np.float32)

    if query.ndim != 1:
        raise ValueError("Query embedding must be a 1D array.")

    if documents.ndim != 2:
        raise ValueError("Document embeddings must be a 2D array.")

    if query.shape[0] != documents.shape[1]:
        raise ValueError("Query and document embeddings must have the same dimension.")

    if not np.all(np.isfinite(query)):
        raise ValueError("Query embedding contains invalid values.")

    if not np.all(np.isfinite(documents)):
        raise ValueError("Document embeddings contain invalid values.")

    if documents.shape[0] == 0:
        return np.empty(0, dtype=np.float32)

    query_norm = np.linalg.norm(query)
    document_norms = np.linalg.norm(documents, axis=1)

    if query_norm == 0:
        raise ValueError("Query embedding cannot be a zero vector.")

    if np.any(document_norms == 0):
        raise ValueError("Document embeddings cannot contain zero vectors.")

    dot_products = np.dot(documents, query)
    similarities = dot_products / (document_norms * query_norm)

    return similarities.astype(np.float32)

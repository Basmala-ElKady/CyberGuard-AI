import numpy as np
import pytest

from src.retrieval import retrieve_top_k


@pytest.fixture
def sample_data():
    query = np.array([1.0, 0.0])

    embeddings = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
        [0.8, 0.2],
        [-1.0, 0.0]
    ])

    chunks = [
        {"chunk_id": "chunk_1", "text": "Unrelated information."},
        {"chunk_id": "chunk_2", "text": "Exact matching information."},
        {"chunk_id": "chunk_3", "text": "Relevant information."},
        {"chunk_id": "chunk_4", "text": "Opposite information."}
    ]

    return query, embeddings, chunks


def test_returns_top_k_results(sample_data):
    query, embeddings, chunks = sample_data

    results = retrieve_top_k(query, embeddings, chunks, top_k=2)

    assert len(results) == 2


def test_results_are_sorted_by_similarity(sample_data):
    query, embeddings, chunks = sample_data

    results = retrieve_top_k(query, embeddings, chunks, top_k=4)

    scores = [result["similarity_score"] for result in results]

    assert scores == sorted(scores, reverse=True)


def test_most_relevant_chunk_is_first(sample_data):
    query, embeddings, chunks = sample_data

    results = retrieve_top_k(query, embeddings, chunks, top_k=1)

    assert results[0]["chunk_id"] == "chunk_2"


def test_similarity_score_is_included(sample_data):
    query, embeddings, chunks = sample_data

    results = retrieve_top_k(query, embeddings, chunks, top_k=2)

    assert "similarity_score" in results[0]
    assert results[0]["similarity_score"] == pytest.approx(1.0)


def test_returns_all_chunks_when_top_k_is_larger(sample_data):
    query, embeddings, chunks = sample_data

    results = retrieve_top_k(query, embeddings, chunks, top_k=10)

    assert len(results) == 4


def test_empty_chunks():
    query = np.array([1.0, 0.0])
    embeddings = np.empty((0, 2))

    results = retrieve_top_k(query, embeddings, [], top_k=3)

    assert results == []


def test_invalid_top_k(sample_data):
    query, embeddings, chunks = sample_data

    with pytest.raises(ValueError):
        retrieve_top_k(query, embeddings, chunks, top_k=0)


def test_mismatched_chunks_and_embeddings(sample_data):
    query, embeddings, chunks = sample_data

    with pytest.raises(ValueError):
        retrieve_top_k(query, embeddings, chunks[:2], top_k=2)

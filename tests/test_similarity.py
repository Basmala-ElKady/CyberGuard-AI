import numpy as np
import pytest

from src.similarity import cosine_similarity


def test_identical_vectors_return_one():
    query = np.array([1, 0, 0])
    documents = np.array([[1, 0, 0]])

    scores = cosine_similarity(query, documents)

    assert scores.shape == (1,)
    assert scores[0] == pytest.approx(1.0)


def test_orthogonal_vectors_return_zero():
    query = np.array([1, 0])
    documents = np.array([[0, 1]])

    scores = cosine_similarity(query, documents)

    assert scores[0] == pytest.approx(0.0)


def test_opposite_vectors_return_negative_one():
    query = np.array([1, 0])
    documents = np.array([[-1, 0]])

    scores = cosine_similarity(query, documents)

    assert scores[0] == pytest.approx(-1.0)


def test_multiple_documents():
    query = np.array([1, 0])
    documents = np.array([[1, 0], [0, 1], [-1, 0]])

    scores = cosine_similarity(query, documents)

    assert scores.shape == (3,)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(-1.0)


def test_empty_documents():
    query = np.array([1, 0])
    documents = np.empty((0, 2))

    scores = cosine_similarity(query, documents)

    assert scores.shape == (0,)


def test_mismatched_dimensions():
    query = np.array([1, 0])
    documents = np.array([[1, 0, 0]])

    with pytest.raises(ValueError):
        cosine_similarity(query, documents)


def test_zero_query_vector():
    query = np.array([0, 0])
    documents = np.array([[1, 0]])

    with pytest.raises(ValueError):
        cosine_similarity(query, documents)


def test_zero_document_vector():
    query = np.array([1, 0])
    documents = np.array([[0, 0]])

    with pytest.raises(ValueError):
        cosine_similarity(query, documents)

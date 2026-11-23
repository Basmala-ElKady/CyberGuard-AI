import json

import numpy as np
import pytest

from src.data_loader import load_chunks
from src.rag_pipeline import RAGPipeline


class FakeEmbeddingModel:
    def encode_documents(self, texts):
        return np.array([
            [1.0, 0.0],
            [0.0, 1.0],
        ], dtype=np.float32)

    def encode_query(self, query):
        return np.array([1.0, 0.0], dtype=np.float32)


def fake_answer_generator(question, context):
    return f"Generated answer for: {question}"


@pytest.fixture
def sample_chunks(tmp_path):
    chunks = [
        {
            "chunk_id": "mfa.txt:1",
            "text": "MFA adds a separate sign-in check.",
            "metadata": {
                "title": "MFA Guide",
                "publisher": "CISA",
                "source_url": "https://example.com/mfa",
            },
        },
        {
            "chunk_id": "sql.txt:1",
            "text": "SQL injection targets database queries.",
            "metadata": {
                "title": "SQL Injection Guide",
                "publisher": "OWASP",
                "source_url": "https://example.com/sql",
            },
        },
    ]

    file_path = tmp_path / "chunks.jsonl"

    with file_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk) + "\n")

    return file_path


def test_load_chunks(sample_chunks):
    chunks = load_chunks(sample_chunks)

    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "mfa.txt:1"


def test_pipeline_initialization(sample_chunks):
    pipeline = RAGPipeline(
        chunks_path=sample_chunks,
        embedding_model=FakeEmbeddingModel(),
        answer_generator=fake_answer_generator,
    )

    assert len(pipeline.chunks) == 2
    assert pipeline.document_embeddings.shape == (2, 2)


def test_pipeline_returns_answer_and_sources(sample_chunks):
    pipeline = RAGPipeline(
        chunks_path=sample_chunks,
        embedding_model=FakeEmbeddingModel(),
        answer_generator=fake_answer_generator,
    )

    result = pipeline.ask("How does MFA work?")

    assert "answer" in result
    assert "sources" in result
    assert "retrieved_chunks" in result
    assert result["answer"] == "Generated answer for: How does MFA work?"


def test_pipeline_retrieves_relevant_chunk(sample_chunks):
    pipeline = RAGPipeline(
        chunks_path=sample_chunks,
        embedding_model=FakeEmbeddingModel(),
        answer_generator=fake_answer_generator,
    )

    result = pipeline.ask("How does MFA work?")

    assert result["retrieved_chunks"][0]["chunk_id"] == "mfa.txt:1"


def test_pipeline_includes_source_information(sample_chunks):
    pipeline = RAGPipeline(
        chunks_path=sample_chunks,
        embedding_model=FakeEmbeddingModel(),
        answer_generator=fake_answer_generator,
    )

    result = pipeline.ask("How does MFA work?")

    assert result["sources"][0]["title"] == "MFA Guide"
    assert result["sources"][0]["publisher"] == "CISA"
    assert result["sources"][0]["source_url"] == "https://example.com/mfa"


def test_pipeline_rejects_empty_question(sample_chunks):
    pipeline = RAGPipeline(
        chunks_path=sample_chunks,
        embedding_model=FakeEmbeddingModel(),
        answer_generator=fake_answer_generator,
    )

    with pytest.raises(ValueError):
        pipeline.ask("   ")


def test_pipeline_rejects_invalid_top_k(sample_chunks):
    with pytest.raises(ValueError):
        RAGPipeline(
            chunks_path=sample_chunks,
            top_k=0,
            embedding_model=FakeEmbeddingModel(),
            answer_generator=fake_answer_generator,
        )


def test_pipeline_rejects_missing_chunks_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        RAGPipeline(
            chunks_path=tmp_path / "missing.jsonl",
            embedding_model=FakeEmbeddingModel(),
            answer_generator=fake_answer_generator,
        )

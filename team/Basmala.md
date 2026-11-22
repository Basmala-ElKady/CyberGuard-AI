# Basmala - Project Lead and RAG Engineer

Branch: feature/rag-pipeline

## Responsibilities

- Coordinate project integration and progress.
- Implement the core RAG retrieval pipeline.
- Load the embedding model.
- Generate embeddings for document chunks.
- Implement cosine similarity using NumPy.
- Implement Top-K retrieval.
- Return retrieved chunks with source names and similarity scores.
- Integrate the retrieval output with the LLM module.

## Assigned Files

- src/embeddings.py
- src/similarity.py
- src/retrieval.py
- src/rag_pipeline.py

## Required Functions

- embed_texts(texts)
- cosine_similarity(query_vector, document_vectors)
- retrieve(query, chunks, embeddings, top_k=3)
- answer_question(question)

## Completion Criteria

- Embeddings are generated successfully.
- NumPy calculates cosine similarity.
- Top-K returns the most relevant chunks.
- Retrieved results preserve source metadata.
- The retrieval pipeline works with the document loader.
- The complete pipeline can pass context to the LLM.

## Integration Responsibility

- Agree on function interfaces with all team members.
- Review pull requests.
- Resolve integration issues.
- Verify the complete RAG pipeline.

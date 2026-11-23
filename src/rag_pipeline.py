from pathlib import Path

from src.data_loader import load_chunks
from src.embeddings import EmbeddingModel
from src.llm_client import generate_answer
from src.retrieval import retrieve_top_k


class RAGPipeline:
    """
    Connect document loading, embeddings, retrieval,
    and LLM answer generation.
    """

    def __init__(
        self,
        chunks_path="chunks.jsonl",
        top_k=3,
        embedding_model=None,
        answer_generator=None,
    ):
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        self.top_k = top_k

        self.chunks = load_chunks(chunks_path)

        self.embedding_model = embedding_model or EmbeddingModel()
        self.answer_generator = answer_generator or generate_answer

        document_texts = [chunk["text"] for chunk in self.chunks]

        self.document_embeddings = self.embedding_model.encode_documents(
            document_texts
        )

        if self.document_embeddings.shape[0] != len(self.chunks):
            raise ValueError(
                "The number of document embeddings does not match the chunks."
            )

    def _build_context(self, retrieved_chunks):
        context_parts = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk.get("metadata", {})

            title = metadata.get("title") or metadata.get("document", "Unknown")
            publisher = metadata.get("publisher", "Unknown")
            source_url = metadata.get("source_url", "Not provided")

            context_parts.append(
                f"[Source {index}]\n"
                f"Title: {title}\n"
                f"Publisher: {publisher}\n"
                f"Source URL: {source_url}\n"
                f"Content:\n{chunk['text']}"
            )

        return "\n\n".join(context_parts)

    def _build_sources(self, retrieved_chunks):
        sources = []
        seen_urls = set()

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})
            source_url = metadata.get("source_url")

            if source_url and source_url in seen_urls:
                continue

            if source_url:
                seen_urls.add(source_url)

            sources.append({
                "title": metadata.get("title")
                    or metadata.get("document", "Unknown"),
                "publisher": metadata.get("publisher", "Unknown"),
                "source_url": source_url,
                "similarity_score": chunk["similarity_score"],
                "chunk_id": chunk["chunk_id"],
            })

        return sources

    def ask(self, question):
        """
        Answer a question using retrieved knowledge-base context.

        Returns:
            Dictionary containing answer, sources, and retrieved_chunks.
        """

        if not isinstance(question, str):
            raise TypeError("Question must be a string.")

        if not question.strip():
            raise ValueError("Question must not be empty.")

        query_embedding = self.embedding_model.encode_query(question)

        retrieved_chunks = retrieve_top_k(
            query_embedding=query_embedding,
            document_embeddings=self.document_embeddings,
            chunks=self.chunks,
            top_k=self.top_k,
        )

        context = self._build_context(retrieved_chunks)

        answer = self.answer_generator(question, context)

        return {
            "answer": answer,
            "sources": self._build_sources(retrieved_chunks),
            "retrieved_chunks": retrieved_chunks,
        }

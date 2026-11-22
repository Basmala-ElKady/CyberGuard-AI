# CyberGuard AI - Team Workflow

## Team Members

| Member | Responsibility | Branch |
|---|---|---|
| Basmala | Project Lead and RAG Pipeline | feature/rag-pipeline |
| Hany | Knowledge Base and Data Processing | feature/knowledge-base |
| Mohamed | LLM Integration | feature/llm-integration |
| Hoda | Streamlit UI and Evaluation | feature/ui-evaluation |

## Parallel Development Rules

1. Each member works on their assigned branch.
2. Do not commit directly to main.
3. Follow the agreed function interfaces.
4. Commit small, working changes.
5. Push changes regularly.
6. Open a Pull Request when a task is ready.
7. Review integration before merging.

## Shared Function Interfaces

- load_documents(folder)
- chunk_documents(documents)
- embed_texts(texts)
- cosine_similarity(query_vector, document_vectors)
- retrieve(query, chunks, embeddings, top_k=3)
- generate_answer(question, context)
- answer_question(question)

## Integration Checkpoints

### Day 1
- Documents load.
- Chunking works.
- Embeddings are generated.
- NumPy similarity works.
- Top-K retrieval works.
- LLM API works.
- First end-to-end question succeeds.

### Day 2
- Streamlit interface works.
- At least 10 questions are evaluated.
- RAG and No-RAG are compared.
- README is complete.
- Final application runs from a clean setup.

## Discussion Preparation

Every team member must understand:
- What RAG means.
- Why chunking is needed.
- What embeddings represent.
- How cosine similarity works.
- How Top-K retrieval works.
- How retrieved context reaches the LLM.
- How the evaluation compares RAG and No-RAG.

# CyberGuard AI

A RAG-powered cybersecurity awareness assistant.

## Project Goal
Help students, beginner developers, and general users understand cybersecurity topics through answers grounded in a trusted knowledge base.

## Core Technologies
- Python
- Streamlit
- Sentence Transformers
- NumPy
- Pretrained Instruct LLM
- Groq API

## RAG Pipeline
1. Load cybersecurity documents.
2. Extract and clean document text.
3. Split documents into chunks.
4. Generate embeddings.
5. Calculate cosine similarity using NumPy.
6. Retrieve the Top-K relevant chunks.
7. Send retrieved context and the user question to a pretrained LLM.
8. Display the generated answer and source documents.

## Project Structure
- `knowledge_base/`: 20+ source documents.
- `src/`: RAG and LLM implementation.
- `evaluation/`: questions, results, and evaluation scripts.
- `tests/`: tests for retrieval.
- `app.py`: Streamlit application.

## Team Responsibilities
- Basmala: Project Lead and RAG Pipeline.
- Hany: Knowledge Base and Data Processing.
- Mohamed: LLM Integration.
- Hoda: Streamlit UI and Evaluation.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `GROQ_API_KEY` to your Groq API key.
`GROQ_MODEL` is optional and defaults to `openai/gpt-oss-120b`.
Each teammate should configure their local `.env`. If the team uses a shared
key, retrieve it from the team's secret manager. Keep placeholders in `.env.example`.

## Run
```bash
streamlit run app.py
```

Ask a cybersecurity question in the chat to see an answer, the retrieved sources,
and their cosine similarity scores when available. The first question may take
longer while the app downloads the embedding model if needed and computes the
knowledge base embeddings.

## Evaluation
Use the same 10+ questions in two experiments:
- LLM without RAG.
- LLM with RAG.

Evaluate relevance, correctness, and completeness. Report actual results only.


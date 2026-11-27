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

## Run
```bash
streamlit run app.py
```

Ask a cybersecurity question in the chat to see an answer, the retrieved sources,
and their cosine similarity scores when available. The first question may take
longer while the app downloads the embedding model if needed and computes the
knowledge base embeddings.

## Evaluation
The paired evaluation uses the same questions and configured LLM in two conditions:

- Experiment A: LLM without retrieved context.
- Experiment B: LLM with retrieved context.

Answers are scored from 1 to 5 for relevance, correctness, and completeness.
Recorded answers, per-question scores, and evaluator notes are in
[`evaluation/results.csv`](evaluation/results.csv). The full-set averages are
in [`evaluation/summary.csv`](evaluation/summary.csv), with the full comparison
chart at [`evaluation/comparison.svg`](evaluation/comparison.svg).

The current results contain 12 questions: 11 in-scope cybersecurity questions
and one out-of-scope question. Scope-specific summaries are calculated directly
from the recorded score columns; this command does not call the LLM or modify
answers or scores:

```bash
python evaluation/summarize_scopes.py
```

It writes the recomputed all-question summary to
[`evaluation/summary_all.csv`](evaluation/summary_all.csv), the 11-question
in-scope summary to [`evaluation/summary_in_scope.csv`](evaluation/summary_in_scope.csv),
the out-of-scope summary to
[`evaluation/summary_out_of_scope.csv`](evaluation/summary_out_of_scope.csv),
and the in-scope comparison chart to
[`evaluation/comparison_in_scope.svg`](evaluation/comparison_in_scope.svg).
The command preserves the existing `results.csv`, `summary.csv`, and
`comparison.svg` files. See [`evaluation/audit_report.md`](evaluation/audit_report.md)
for the methodology, retrieval audit, and interpretation of the full and
scope-specific results.


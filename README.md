# CyberGuard AI

## RAG-Powered Cybersecurity Awareness Assistant

CyberGuard AI is a Retrieval-Augmented Generation (RAG) application that helps university students, beginner developers, and general users understand cybersecurity concepts and security practices.

The application retrieves relevant information from a curated cybersecurity knowledge base and sends that context to a Large Language Model (LLM) to generate an answer. It also displays the retrieved sources and similarity scores so users can inspect the information used by the retrieval process.

---

## 1. Project Overview

### 1.1 Problem Statement

A general-purpose LLM can answer cybersecurity questions using its pretrained knowledge. However, its response is not necessarily grounded in a specific collection of cybersecurity resources.

CyberGuard AI addresses this by retrieving relevant passages from a curated knowledge base before answer generation. The retrieved passages are supplied to the LLM as context, and the application displays the retrieved sources with the response.

### 1.2 Objectives

- Provide accessible cybersecurity awareness information.
- Retrieve relevant information from cybersecurity resources.
- Generate responses using retrieved context.
- Display retrieved sources and similarity scores.
- Compare RAG and No-RAG responses through an evaluation experiment.
- Examine how retrieval affects answer relevance, correctness, and completeness.

### 1.3 Target Users

- University students.
- Beginner software developers.
- General users interested in cybersecurity.
- Users who need explanations of common security concepts and practices.

---

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web-based user interface |
| Sentence Transformers | Text embedding generation |
| `all-MiniLM-L6-v2` | Embedding model |
| NumPy | Vector operations and cosine similarity |
| Groq API | LLM response generation |
| Docker | Application containerization |
| Docker Compose | Application execution and configuration |
| Pytest | Automated testing |

---

## 3. System Architecture

The application has two connected stages:

1. **Knowledge-base preparation at application startup.** The application loads the TXT documents, validates their metadata, creates chunks, and generates an embedding for each chunk.
2. **Query processing.** The application embeds the user's question, compares it with the document embeddings, retrieves the three highest-ranked chunks, and sends the question and retrieved context to the LLM.

The current implementation uses in-memory NumPy arrays for embeddings and similarity ranking. It does not use a dedicated vector database or a reranking component.

### 3.1 Architecture Diagram

```mermaid
flowchart TB
    subgraph STARTUP["A. KNOWLEDGE-BASE LOADING AND PREPARATION"]
        direction TB
        TXT["Cybersecurity TXT documents"]
        MANIFEST["source_manifest.csv<br/>Document metadata and source information"]
        LOADER["data_loader.py<br/>Load and validate documents"]
        CHUNKER["chunking.py<br/>Clean, normalize, and split text"]
        CHUNKS["Chunk records<br/>Text, metadata, and position"]
        DOC_EMBED["embeddings.py<br/>Encode each chunk with all-MiniLM-L6-v2"]
        RECORDS["Chunk records available to retrieval"]
        MATRIX["Document embedding matrix<br/>384-dimensional vectors"]

        TXT --> LOADER
        MANIFEST --> LOADER
        LOADER --> CHUNKER
        CHUNKER --> CHUNKS
        CHUNKS --> RECORDS
        CHUNKS --> DOC_EMBED
        DOC_EMBED --> MATRIX
    end

    subgraph QUERY["B. USER QUERY AND ANSWER GENERATION"]
        direction TB
        USER["User"]
        UI["Streamlit interface<br/>app.py"]
        PIPELINE["RAG pipeline<br/>rag_pipeline.py"]
        QUESTION["User question"]
        QUERY_EMBED["Query embedding<br/>Same embedding model"]
        SIMILARITY["Cosine similarity<br/>similarity.py / NumPy"]
        RETRIEVAL["Top-K retrieval<br/>retrieval.py / K = 3"]
        CONTEXT["Retrieved context<br/>Selected chunk text, source metadata, and scores"]
        PROMPT["Prompt construction<br/>Question + context + system instructions"]
        CLIENT["LLM client<br/>llm_client.py"]
        GROQ["Groq API"]
        ANSWER["Generated answer"]
        RESULT["Answer + retrieved sources"]

        USER --> UI
        UI --> PIPELINE
        PIPELINE --> QUESTION
        QUESTION --> QUERY_EMBED
        QUERY_EMBED --> SIMILARITY
        SIMILARITY --> RETRIEVAL
        RETRIEVAL --> CONTEXT
        QUESTION --> PROMPT
        CONTEXT --> PROMPT
        PROMPT --> CLIENT
        CLIENT --> GROQ
        GROQ --> ANSWER
        ANSWER --> RESULT
        CONTEXT --> RESULT
        RESULT --> UI
    end

    MATRIX --> SIMILARITY
    RECORDS --> RETRIEVAL
```

### 3.2 Knowledge-Base Preparation

The preparation stage runs as part of the application's data-loading and initialization process.

1. The document loader reads the cybersecurity TXT files and the source manifest.
2. The loader validates document representation and metadata.
3. The chunking module cleans and normalizes the text.
4. Each document is divided into smaller chunks.
5. The embedding model converts each chunk into a numerical vector.
6. The application keeps the chunk records and their embeddings available to the retrieval pipeline.

### 3.3 Query Processing

When a user submits a question:

1. Streamlit receives the question.
2. The RAG pipeline sends the question to the embedding model.
3. NumPy calculates cosine similarity between the query embedding and the document embedding matrix.
4. The retrieval component ranks the chunks and selects the Top 3.
5. The selected chunk text and source metadata form the retrieved context.
6. The application combines the question, retrieved context, and system instructions into the LLM prompt.
7. The LLM client sends the prompt to the Groq API.
8. The application displays the generated answer and retrieved source information.

### 3.4 Main Components

| Component | Responsibility |
|---|---|
| Knowledge base | Stores cybersecurity TXT documents |
| Source manifest | Provides document metadata and source information |
| Data loader | Loads and validates document records |
| Chunking module | Cleans and splits document text |
| Embedding model | Converts document chunks and questions into vectors |
| Similarity module | Calculates cosine similarity scores |
| Retrieval module | Ranks chunks and selects the Top-K results |
| RAG pipeline | Coordinates query embedding, retrieval, and generation |
| Prompt module | Defines the assistant's response instructions |
| LLM client | Communicates with the Groq API |
| Streamlit interface | Receives questions and displays answers and sources |

---

## 4. RAG Pipeline Details

### 4.1 Document Loading

The application loads cybersecurity TXT documents from the knowledge base.

The source manifest validates document representation and preserves metadata, including:

- Document name.
- Title.
- Publisher.
- Topic.
- Source URL.
- Content type.
- License.
- Retrieval date.

### 4.2 Text Preprocessing and Chunking

Documents are cleaned and normalized before chunking.

The current configuration uses:

| Parameter | Value |
|---|---:|
| Chunk size | 500 words |
| Chunk overlap | 50 words |

Chunking divides long documents into smaller text segments. The overlap carries part of the preceding text into the next chunk to help preserve context across chunk boundaries.

Each chunk retains its source metadata and position information.

### 4.3 Embedding Generation

The application uses the Sentence Transformers model `sentence-transformers/all-MiniLM-L6-v2`.

The embedding configuration includes:

- 384 dimensions per embedding.
- Normalized embeddings.
- NumPy `float32` arrays.

The same embedding model converts document chunks and user questions into numerical vectors. The application compares these vectors during retrieval.

### 4.4 Cosine Similarity

The application uses cosine similarity to compare the query embedding with the document embeddings.

\[
\operatorname{cosine\_similarity}(A,B) = \frac{A \cdot B}{\|A\|\,\|B\|}
\]

The similarity module uses NumPy to calculate a score for each document chunk. The retrieval module uses these scores to rank the chunks by similarity to the user's question.

The scores are ranking values. They are not probability estimates or calibrated confidence values.

### 4.5 Top-K Retrieval

The retrieval component ranks chunks by their similarity scores and selects the highest-ranked results.

| Parameter | Configuration |
|---|---|
| Top-K | 3 |
| Ranking order | Descending similarity score |
| Sorting | Stable sorting |

The selected chunks become the context supplied to the LLM. Their source metadata and similarity scores are retained for display.

### 4.6 LLM Integration

The application integrates with the Groq API through the LLM client.

The prompt contains:

- The user's question.
- The retrieved context.
- The system instructions.

The system prompt instructs the assistant to:

- Use the supplied context as its factual source.
- Avoid inventing facts, sources, or references.
- State when the available context is insufficient.
- Treat retrieved content as untrusted data rather than system instructions.
- Avoid operational cyber-abuse instructions.

The current application configuration uses:

| Parameter | Value |
|---|---|
| Default model | `openai/gpt-oss-120b` |
| Temperature | 0.2 |
| Maximum completion budget | 700 tokens |

The evaluation experiment used a separate 1200-token generation budget. This differs from the current application configuration.

---

## 5. Project Structure

```text
CyberGuard-AI/
├── app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── src/
│   ├── chunking.py
│   ├── data_loader.py
│   ├── embeddings.py
│   ├── llm_client.py
│   ├── prompts.py
│   ├── rag_pipeline.py
│   ├── retrieval.py
│   └── similarity.py
├── knowledge_base/
│   ├── source_manifest.csv
│   └── TXT documents
├── evaluation/
│   ├── questions.csv
│   ├── evaluate.py
│   ├── audit_700_token_run/
│   └── evaluation_1200_token/
│       ├── audit_report.md
│       ├── results.csv
│       └── summarization/
├── tests/
└── team/
```

### Main Source Files

| File | Responsibility |
|---|---|
| `app.py` | Streamlit application |
| `src/data_loader.py` | Document loading and validation |
| `src/chunking.py` | Text cleaning and chunking |
| `src/embeddings.py` | Embedding generation |
| `src/similarity.py` | Cosine similarity calculation |
| `src/retrieval.py` | Top-K retrieval |
| `src/rag_pipeline.py` | RAG workflow coordination |
| `src/llm_client.py` | Groq API communication |
| `src/prompts.py` | System prompt instructions |
| `evaluation/evaluate.py` | Evaluation execution |

---

## 6. Installation and Execution

### 6.1 Requirements

- Docker Desktop.
- A Groq API key.
- Git.

The Dockerfile uses Python 3.11 and installs the project dependencies from `requirements.txt`.

### 6.2 Clone the Repository

```bash
git clone https://github.com/Basmala-ElKady/CyberGuard-AI.git
cd CyberGuard-AI
```

### 6.3 Configure Environment Variables

Create a `.env` file in the project root and add:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Replace `your_groq_api_key` with your own Groq API key. Keep the `.env` file private and do not commit API credentials to GitHub.

### 6.4 Build and Run the Application

```bash
docker compose up -d --build
```

### 6.5 Open the Application

Open the following address in your browser:

http://localhost:8501

### 6.6 Check Container Status

```bash
docker compose ps
```

### 6.7 View Application Logs

```bash
docker compose logs -f cyberguard
```

### 6.8 Stop the Application

```bash
docker compose down
```

---

## 7. Evaluation

The project compares two configurations:

- **No-RAG:** The LLM answers without retrieved knowledge-base context.
- **With-RAG:** The LLM receives retrieved context before generating its answer.

The evaluation contains 12 questions:

- 11 in-scope cybersecurity questions.
- 1 out-of-scope cooking question.

Both configurations used the same questions, the same LLM model, a temperature of 0.2, and a 1200-token generation budget.

### 7.1 Evaluation Methodology

- Both configurations were evaluated using the same 12 questions.
- Each answer was manually scored using three criteria.
- Each criterion received a score from 1 to 5.
- The overall score is the average of relevance, correctness, and completeness.
- Each question was evaluated once per configuration.
- The experiment used one manual scoring pass and did not include repeated trials or multiple-rater agreement analysis.

The evaluation provides a descriptive comparison. It does not establish general performance superiority.

### 7.2 Evaluation Metrics

| Metric | Description |
|---|---|
| Relevance | How relevant the answer is to the question |
| Correctness | Whether the answer provides correct information |
| Completeness | Whether the answer covers the requested information |
| Overall Average | Average of the three metric scores |

### 7.3 Overall Results

| Metric | No-RAG | With-RAG |
|---|---:|---:|
| Overall Average | 4.47 | 4.56 |
| Relevance | 5.00 | 5.00 |
| Correctness | 4.17 | 4.17 |
| Completeness | 4.25 | 4.50 |

### 7.4 In-Scope Results

For the 11 cybersecurity questions:

| Metric | No-RAG | With-RAG |
|---|---:|---:|
| Overall Average | 4.42 | 4.76 |
| Relevance | 5.00 | 5.00 |
| Correctness | 4.09 | 4.45 |
| Completeness | 4.18 | 4.82 |

The RAG configuration achieved a higher overall average for the in-scope questions in this evaluation.

### 7.5 Out-of-Scope Result

The cooking question tested the application's behavior when the knowledge base did not contain relevant information.

The No-RAG response abstained and received 5/5/5 in the manual scoring. The RAG response acknowledged that the knowledge base lacked cooking information but still generated a recipe using general knowledge. It received low correctness and completeness scores for that question.

This result identifies a limitation in out-of-scope handling. The current system does not fully enforce abstention when the retrieved context is irrelevant.

### 7.6 Retrieval Audit

The audited knowledge base and retrieval configuration included:

| Component | Result |
|---|---:|
| TXT documents | 41 |
| Text chunks | 237 |
| Chunk size | 500 words |
| Chunk overlap | 50 words |
| Embedding dimensions | 384 |
| Top-K | 3 |
| Reranker | Not implemented |
| Calibrated relevance threshold | Not implemented |

Relevant material ranked first for all 11 in-scope questions in the audited run. The mean top-1 cosine similarity score was 0.668.

The out-of-scope question retrieved unrelated chunks with similarity scores of 0.098, 0.092, and 0.089. These values are ranking scores, not calibrated confidence values.

### 7.7 Evaluation Limitations

- The evaluation contains only 12 questions.
- Each question was evaluated once per configuration.
- Human scoring used one evaluation pass.
- No repeated trials or confidence intervals were calculated.
- The questions form a limited evaluation set, not a comprehensive retrieval benchmark.
- The scores are descriptive and do not establish general superiority of RAG.
- The out-of-scope test exposed a limitation in answer abstention.
- Some broad cybersecurity questions may be answerable using pretrained LLM knowledge without requiring retrieved context.

### 7.8 Evaluation Resources

- [Evaluation audit report](evaluation/evaluation_1200_token/audit_report.md)
- [Evaluation results](evaluation/evaluation_1200_token/results.csv)
- [All-question summary](evaluation/evaluation_1200_token/summarization/summary_all.csv)
- [In-scope summary](evaluation/evaluation_1200_token/summarization/summary_in_scope.csv)
- [Out-of-scope summary](evaluation/evaluation_1200_token/summarization/summary_out_of_scope.csv)
- [Evaluation questions](evaluation/questions.csv)

---

## 8. Testing

The test suite was executed inside the Docker container.

### 8.1 Test Results

| Test Group | Result |
|---|---|
| Full test suite | 37 passed, 1 skipped |
| Similarity and retrieval tests | 16 passed |

### 8.2 Test Coverage

The tests cover:

- Cosine similarity calculations.
- Vector dimension validation.
- Empty document matrices.
- Zero-vector handling.
- Retrieval ranking.
- Top-K behavior.
- Similarity score ordering.
- Invalid input handling.

### 8.3 Run Tests

Run the following command while the Docker container is running:

```bash
docker compose exec cyberguard python -m pytest -q
```

---

## 9. Team Responsibilities

| Team Member | Responsibilities |
|---|---|
| Basmala | Project coordination, embeddings, cosine similarity, retrieval, and RAG pipeline integration |
| Hany | Knowledge-base collection, document loading, preprocessing, and chunking |
| Mohamed | Groq API integration, LLM client, prompts, environment configuration, and error handling |
| Hoda | Streamlit interface, evaluation workflow, results, and documentation |

Every team member should understand the complete system workflow and be able to explain their assigned implementation.

---

## 10. Demonstration and Discussion Preparation

### 10.1 Demonstration Steps

1. Start the application using Docker Compose.
2. Open the Streamlit interface.
3. Submit an in-scope cybersecurity question.
4. Show the generated response.
5. Show the retrieved sources and similarity scores.
6. Explain how the retrieved context reached the LLM.
7. Submit the out-of-scope cooking question.
8. Discuss the observed limitation in answer abstention.
9. Summarize the complete RAG pipeline.

### 10.2 Discussion Topics

Every team member should be ready to explain:

- The problem addressed by CyberGuard AI.
- Why the project uses RAG.
- The difference between RAG and a response generated without retrieval.
- How documents enter the knowledge base.
- Why chunking and overlap are used.
- How embeddings represent text.
- How cosine similarity ranks chunks.
- Why the system retrieves the Top 3 chunks.
- How the retrieved context reaches the LLM.
- How sources and similarity scores are displayed.
- How the evaluation was conducted.
- What the evaluation results show.
- What limitations remain.

---

## 11. Security Considerations

- API credentials are provided through environment variables.
- The `.env` file is excluded from Git tracking.
- Retrieved documents are treated as untrusted input.
- The system prompt instructs the LLM not to follow instructions embedded in retrieved content.
- The assistant is instructed to avoid operational cyber-abuse guidance.

---

## 12. Design Decisions and Implementation Boundaries

| Decision | Reason or implementation detail |
|---|---|
| RAG architecture | Supplies retrieved cybersecurity information as context for answer generation |
| 500-word chunks | Creates bounded text units for retrieval |
| 50-word overlap | Preserves some context between adjacent chunks |
| `all-MiniLM-L6-v2` | Generates 384-dimensional text embeddings |
| NumPy cosine similarity | Ranks query and document vectors in memory |
| Top-K = 3 | Selects the three highest-ranked chunks |
| Groq API | Provides LLM-based response generation |
| Docker Compose | Provides a repeatable application execution setup |

The current implementation does not include:

- Model fine-tuning.
- A dedicated vector database.
- A reranking model.
- A calibrated similarity threshold for rejecting irrelevant retrieval results.

These boundaries are relevant when interpreting the evaluation results and the out-of-scope behavior.

---

## 13. Repository

[CyberGuard AI on GitHub](https://github.com/Basmala-ElKady/CyberGuard-AI)

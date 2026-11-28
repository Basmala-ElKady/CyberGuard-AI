
# CyberGuard AI

## RAG-Powered Cybersecurity Awareness Assistant

CyberGuard AI is a Retrieval-Augmented Generation (RAG) application designed to help students, beginner developers, and general users understand cybersecurity concepts and security practices.

The application retrieves relevant information from a curated cybersecurity knowledge base and uses a Large Language Model (LLM) to generate answers grounded in the retrieved context.

---

## 1. Project Objectives

- Provide accessible cybersecurity awareness information.
- Answer cybersecurity questions using trusted knowledge-base resources.
- Connect retrieved knowledge with LLM-generated responses.
- Display retrieved sources to support answer traceability.
- Evaluate the impact of RAG by comparing RAG and No-RAG responses.

## 2. Target Users

- University students.
- Beginner software developers.
- General users interested in cybersecurity.
- Users who need explanations of common security concepts and practices.

## 3. Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| NumPy | Cosine similarity calculation |
| Groq API | LLM response generation |
| Docker | Application containerization |
| Docker Compose | Application execution |
| Pytest | Automated testing |

---

## 4. System Architecture

The application follows a Retrieval-Augmented Generation architecture.

### RAG Workflow

1. The user submits a question through the Streamlit interface.
2. The embedding model converts the question into a vector.
3. The system calculates cosine similarity against the knowledge-base embeddings.
4. The retrieval component selects the Top 3 relevant chunks.
5. The system combines the question with the retrieved context.
6. The Groq API generates a context-grounded response.
7. The interface displays the answer and retrieved sources.

### Knowledge Base Preparation

1. Load cybersecurity TXT documents.
2. Validate document metadata.
3. Clean and normalize text.
4. Split documents into chunks.
5. Generate embeddings for each chunk.
6. Make the chunks and embeddings available to the retrieval pipeline.

---

## 5. RAG Pipeline

### 5.1 Document Loading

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

### 5.2 Text Preprocessing and Chunking

Documents are cleaned and normalized before chunking.

The current configuration uses:

- Chunk size: 500 words.
- Chunk overlap: 50 words.

The overlap preserves context between consecutive chunks. Each chunk retains its source metadata and position information.

### 5.3 Embedding Generation

The application uses `sentence-transformers/all-MiniLM-L6-v2`.

- Embedding dimension: 384.
- Embeddings are normalized.
- NumPy arrays use float32 representation.

The embedding model converts both document chunks and user queries into numerical vectors.

### 5.4 Similarity Calculation

The application uses cosine similarity to measure the relationship between the query embedding and document embeddings.

The formula is:

`Cosine Similarity(A, B) = (A · B) / (||A|| × ||B||)`

NumPy performs the calculation and produces similarity scores for the available chunks.

### 5.5 Top-K Retrieval

The retrieval component ranks chunks by their similarity scores.

The default configuration uses:

- Top-K = 3.
- Descending similarity-score order.
- Stable sorting.

The three highest-ranked chunks are selected as context for the LLM.

### 5.6 LLM Integration

The application integrates with the Groq API.

It sends:

- The user's question.
- The retrieved context.
- The system instructions.

The system prompt instructs the assistant to:

- Use the supplied context as its factual source.
- Avoid inventing sources or references.
- State when the available context is insufficient.
- Treat retrieved content as untrusted data rather than system instructions.
- Avoid operational cyber-abuse instructions.

The current application configuration uses:

- Temperature: 0.2.
- Maximum completion budget: 700 tokens.
- Default model: `openai/gpt-oss-120b`.

The evaluation experiment used a separate 1200-token generation budget.

---

## 6. Project Structure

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
├── evaluation/
│   ├── questions.csv
│   ├── evaluate.py
│   └── evaluation_1200_token/
│       ├── audit_report.md
│       ├── results.csv
│       └── summarization/
├── tests/
└── team/
```

---

## 7. Installation and Execution

### 7.1 Requirements

- Docker Desktop.
- A Groq API key.
- Git.

### 7.2 Clone the Repository

```bash
git clone https://github.com/Basmala-ElKady/CyberGuard-AI.git
cd CyberGuard-AI
```

### 7.3 Configure Environment Variables

Create a `.env` file in the project root.

Add the following variables:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Keep the `.env` file private. Do not commit API credentials to GitHub.

### 7.4 Run the Application

```bash
docker compose up -d --build
```

Open the application in your browser:

[http://localhost:8501](http://localhost:8501)

### 7.5 Check Container Status

```bash
docker compose ps
```

### 7.6 Stop the Application

```bash
docker compose down
```

---

## 8. Evaluation

The project compares two configurations:

- **No-RAG:** The LLM answers without retrieved knowledge-base context.
- **With-RAG:** The LLM receives retrieved context before generating its answer.

The evaluation contains 12 questions:

- 11 in-scope cybersecurity questions.
- 1 out-of-scope cooking question.

Both configurations used the same questions and a 1200-token generation budget.

### 8.1 Evaluation Metrics

Human evaluation used a scale from 1 to 5.

| Metric | Description |
|---|---|
| Relevance | How relevant the answer is to the question |
| Correctness | Whether the answer provides correct information |
| Completeness | Whether the answer covers the requested information |
| Overall Average | Average of the three metric scores |

### 8.2 Overall Results

| Metric | No-RAG | With-RAG |
|---|---:|---:|
| Overall Average | 4.47 | 4.56 |
| Relevance | 5.00 | 5.00 |
| Correctness | 4.17 | 4.17 |
| Completeness | 4.25 | 4.50 |

### 8.3 In-Scope Results

For the 11 cybersecurity questions:

| Metric | No-RAG | With-RAG |
|---|---:|---:|
| Overall Average | 4.42 | 4.76 |
| Relevance | 5.00 | 5.00 |
| Correctness | 4.09 | 4.45 |
| Completeness | 4.18 | 4.82 |

The RAG configuration achieved a higher overall average for the in-scope questions in this evaluation.

### 8.4 Out-of-Scope Result

The cooking question tested the application's behavior when the knowledge base did not contain relevant information.

The RAG response acknowledged that the knowledge base lacked cooking information but still generated a recipe using general knowledge.

This result identifies a limitation in out-of-scope handling.

### 8.5 Retrieval Audit

The audited knowledge base and retrieval configuration included:

- 41 TXT documents.
- 237 text chunks.
- 500-word chunks.
- 50-word overlap.
- 384-dimensional embeddings.
- Top-K = 3.
- No reranker.
- No calibrated relevance threshold.

Relevant material ranked first for all 11 in-scope questions in the audited run.

Cosine similarity scores are ranking scores. They are not probability estimates.

### 8.6 Evaluation Limitations

- The evaluation contains only 12 questions.
- Each question was evaluated once per configuration.
- Human scoring used one evaluation pass.
- No repeated trials or confidence intervals were calculated.
- The scores are descriptive and do not establish general superiority of RAG.
- The out-of-scope test exposed a limitation in answer abstention.

### 8.7 Evaluation Resources

- [Evaluation audit report](evaluation/evaluation_1200_token/audit_report.md)
- [Evaluation results](evaluation/evaluation_1200_token/results.csv)
- [All-question summary](evaluation/evaluation_1200_token/summarization/summary_all.csv)
- [In-scope summary](evaluation/evaluation_1200_token/summarization/summary_in_scope.csv)
- [Out-of-scope summary](evaluation/evaluation_1200_token/summarization/summary_out_of_scope.csv)
- [Evaluation questions](evaluation/questions.csv)

---

## 9. Testing

The test suite was executed inside the Docker container.

| Test Group | Result |
|---|---|
| Full test suite | 37 passed, 1 skipped |
| Similarity and retrieval tests | 16 passed |

The tests cover:

- Similarity calculations.
- Vector validation.
- Retrieval ranking.
- Top-K behavior.
- Invalid input handling.

Run the tests using:

```bash
docker compose exec cyberguard python -m pytest -q
```

---

## 10. Team Responsibilities

| Team Member | Responsibilities |
|---|---|
| Basmala | Project coordination, embeddings, cosine similarity, retrieval, and RAG pipeline integration |
| Hany | Knowledge-base collection, document loading, preprocessing, and chunking |
| Mohamed | Groq API integration, LLM client, prompts, environment configuration, and error handling |
| Hoda | Streamlit interface, evaluation workflow, results, and documentation |

Every team member should understand the complete system workflow and explain their assigned implementation.

---

## 11. Demonstration Preparation

The project demonstration follows this sequence:

1. Start the application using Docker Compose.
2. Open the Streamlit interface.
3. Submit a cybersecurity question.
4. Show the generated response.
5. Explain the retrieved sources.
6. Explain the similarity scores.
7. Submit an out-of-scope question.
8. Discuss the observed limitation.
9. Explain the RAG pipeline from document loading to answer generation.

### Discussion Topics

Every team member should be ready to explain:

- The problem addressed by CyberGuard AI.
- Why the project uses RAG.
- How documents enter the knowledge base.
- Why chunking and overlap are used.
- How embeddings represent text.
- How cosine similarity ranks chunks.
- Why the system retrieves the Top 3 chunks.
- How the retrieved context reaches the LLM.
- How the application handles missing or insufficient context.
- What the evaluation results show.
- What limitations remain.

---

## 12. Security Considerations

- API credentials are stored in environment variables.
- `.env` is excluded from Git tracking.
- Retrieved documents are treated as untrusted input.
- The system prompt instructs the LLM not to follow instructions embedded in retrieved content.
- The application avoids providing operational cyber-abuse instructions.

---

## 13. Design Decisions

| Decision | Reason |
|---|---|
| RAG architecture | Grounds responses in retrieved cybersecurity resources |
| 500-word chunks | Provides bounded text units for retrieval |
| 50-word overlap | Preserves context between adjacent chunks |
| all-MiniLM-L6-v2 | Generates compact 384-dimensional embeddings |
| NumPy cosine similarity | Provides in-memory similarity ranking |
| Top-K = 3 | Supplies the three highest-ranked chunks as context |
| Groq API | Provides LLM-based response generation |
| Docker Compose | Provides a repeatable application execution environment |

The project does not use model fine-tuning or a dedicated vector database.

---

## 14. Repository

[CyberGuard AI on GitHub](https://github.com/Basmala-ElKady/CyberGuard-AI)

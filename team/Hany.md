# Hany - Knowledge Base and Data Processing

Branch: feature/knowledge-base

## Responsibilities

- Collect at least 20 distinct cybersecurity documents.
- Use trusted sources such as OWASP, CISA, and NIST.
- Save each source as a separate TXT file.
- Record the original source URL for every document.
- Implement document loading.
- Extract and clean document text.
- Preserve document names and source metadata.
- Implement document chunking.

## Assigned Files

- knowledge_base/
- src/data_loader.py
- src/chunking.py

## Required Functions

- load_documents(folder)
- chunk_documents(documents)

## Completion Criteria

- At least 20 distinct source documents are available.
- Each document has a recorded source URL.
- Documents load without errors.
- Empty and duplicate documents are handled.
- Chunking works with the collected documents.
- Every chunk retains its source name.

## Important

Coordinate the output format with Basmala before implementation.

Document format:
{
    "text": "Document content...",
    "source": "authentication.txt"
}

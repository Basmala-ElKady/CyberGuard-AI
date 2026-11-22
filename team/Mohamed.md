# Mohamed - LLM Integration

Branch: feature/llm-integration

## Responsibilities

- Select and test an available pretrained Instruct LLM API.
- Verify API access before implementing the integration.
- Configure environment variables.
- Implement the LLM client.
- Create the CyberGuard AI system prompt.
- Send the user question and retrieved context to the LLM.
- Generate answers grounded in the provided context.
- Handle API errors and missing context.
- Return generated answers to the RAG pipeline.

## Assigned Files

- src/llm.py
- .env.example

## Required Function

- generate_answer(question, context)

## Completion Criteria

- API connection works.
- The model receives the question and retrieved context.
- The model follows the context-only instruction.
- The model admits when the context does not contain enough information.
- The answer can be integrated with Basmala's RAG pipeline.
- API keys are not committed to GitHub.

## Important

Test the API at the beginning of the project.
Do not wait until integration day.

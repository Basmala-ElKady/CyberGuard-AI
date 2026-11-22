
"""Groq-backed LLM client for CyberGuard AI; retrieval stays outside this module."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from src.prompts import build_messages


try:
    from groq import (
        Groq,
        APIConnectionError,
        APIStatusError,
        AuthenticationError,
        BadRequestError,
        RateLimitError,
    )
except ImportError:
    Groq = None

    class _GroqError(Exception):
        pass

    class APIConnectionError(_GroqError):
        pass

    class APIStatusError(_GroqError):
        pass

    class AuthenticationError(_GroqError):
        pass

    class BadRequestError(_GroqError):
        pass

    class RateLimitError(_GroqError):
        pass


class LLMConfigurationError(RuntimeError):
    """Raised when the Groq client cannot be configured."""


class LLMRequestError(RuntimeError):
    """Raised when Groq cannot generate an answer."""


def _create_client() -> tuple[Any, str]:
    load_dotenv()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or not api_key.strip():
        raise LLMConfigurationError(
            "GROQ_API_KEY is missing. Set it in the environment or a local .env file."
        )

    if Groq is None:
        raise LLMConfigurationError(
            "The Groq SDK is not installed. Install 'groq'."
        )

    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    if not model:
        raise LLMConfigurationError("GROQ_MODEL must not be empty.")

    try:
        return Groq(api_key=api_key), model
    except Exception as exc:
        raise LLMConfigurationError(
            "Could not initialize the Groq client."
        ) from exc


def generate_answer(question: str, context: str) -> str:
    """Generate an answer using the supplied context.

    Retrieval is handled by the RAG pipeline, not by this module.
    """

    if not isinstance(question, str):
        raise TypeError("question must be a string")

    if not question.strip():
        raise ValueError("question must be a non-empty string")

    if not isinstance(context, str):
        raise TypeError("context must be a string")

    client, model = _create_client()
    messages = build_messages(question, context)

    try:
        result = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=700,
        )

    except AuthenticationError as exc:
        raise LLMRequestError(
            "Groq authentication failed; check GROQ_API_KEY."
        ) from exc

    except RateLimitError as exc:
        raise LLMRequestError(
            "Groq rate limit reached; try again later."
        ) from exc

    except APIConnectionError as exc:
        raise LLMRequestError(
            "Could not connect to Groq."
        ) from exc

    except BadRequestError as exc:
        raise LLMRequestError(
            "Groq rejected the request; check its inputs and model."
        ) from exc

    except APIStatusError as exc:
        raise LLMRequestError(
            "Groq returned an API server error."
        ) from exc

    except Exception as exc:
        raise LLMRequestError(
            "Unexpected error while requesting an answer from Groq."
        ) from exc

    choices = getattr(result, "choices", None)
    message = choices[0].message if choices else None
    answer = getattr(message, "content", None)

    if not isinstance(answer, str) or not answer.strip():
        raise LLMRequestError("Groq returned an empty response.")

    return answer.strip()

"""Offline unit tests plus opt-in live checks for the Groq integration.

Run offline tests with: python -m pytest src/test_llm.py -v
Set RUN_GROQ_LIVE_TESTS=1 and GROQ_API_KEY to opt into real API calls.
"""

import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src import llm_client
from src.prompts import SYSTEM_PROMPT, build_messages
import httpx

def _response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_prompt_separates_instruction_context_and_question():
    messages = build_messages("What is phishing?", "Phishing uses deceptive messages.")
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "Phishing uses deceptive messages." in messages[1]["content"]
    assert "What is phishing?" in messages[1]["content"]


@pytest.mark.parametrize("question", ["", "   ", None, 4])
def test_invalid_question(question):
    with pytest.raises((TypeError, ValueError)):
        llm_client.generate_answer(question, "context")


def test_invalid_context():
    with pytest.raises(TypeError):
        llm_client.generate_answer("Question?", None)


def test_missing_key_is_clear_and_does_not_call_api():
    with patch.dict(os.environ, {}, clear=True), patch.object(llm_client, "Groq", Mock()):
        with patch.object(llm_client, "load_dotenv"):
            with pytest.raises(llm_client.LLMConfigurationError, match="GROQ_API_KEY"):
                llm_client.generate_answer("Question?", "context")


def test_generate_sends_context_and_returns_clean_answer():
    client = Mock()
    client.chat.completions.create.return_value = _response("  Phishing uses deceptive messages.  ")
    with patch.object(llm_client, "_create_client", return_value=(client, "test-model")):
        answer = llm_client.generate_answer("What is phishing?", "Phishing uses deceptive messages.")
    assert answer == "Phishing uses deceptive messages."
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "test-model"
    assert "Phishing uses deceptive messages." in kwargs["messages"][1]["content"]
    assert kwargs["temperature"] == 0.2


def test_empty_context_is_explicitly_marked_for_sufficiency_check():
    client = Mock()
    client.chat.completions.create.return_value = _response("The available context is insufficient.")
    with patch.object(llm_client, "_create_client", return_value=(client, "test-model")):
        answer = llm_client.generate_answer("How do I secure a server?", "")
    assert "insufficient" in answer.lower()
    assert "Assess whether it is relevant and sufficient" in client.chat.completions.create.call_args.kwargs["messages"][1]["content"]


def test_unrelated_context_can_be_reported_as_insufficient():
    client = Mock()
    client.chat.completions.create.return_value = _response(
        "The available context is insufficient to answer this question."
    )
    with patch.object(llm_client, "_create_client", return_value=(client, "test-model")):
        answer = llm_client.generate_answer(
            "How do I identify phishing?", "The Linux kernel manages processes and memory."
        )
    assert "insufficient" in answer.lower()
    sent_context = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "Linux kernel" in sent_context



def test_api_error_is_translated_without_secret():
    client = Mock()

    error = llm_client.RateLimitError(
        "Rate limit reached",
        response=httpx.Response(
            429,
            request=httpx.Request(
                "POST",
                "https://api.groq.com"
            ),
        ),
        body={"message": "private detail"},
    )

    client.chat.completions.create.side_effect = error

    with patch.object(
        llm_client,
        "_create_client",
        return_value=(client, "test-model"),
    ):
        with pytest.raises(
            llm_client.LLMRequestError,
            match="rate limit",
        ) as exc:
            llm_client.generate_answer("Question?", "Context")

    assert "private detail" not in str(exc.value)



def test_empty_response_raises():
    client = Mock()
    client.chat.completions.create.return_value = _response(" ")
    with patch.object(llm_client, "_create_client", return_value=(client, "test-model")):
        with pytest.raises(llm_client.LLMRequestError, match="empty response"):
            llm_client.generate_answer("Question?", "Context")


@pytest.mark.skipif(
    os.getenv("RUN_GROQ_LIVE_TESTS") != "1" or not os.getenv("GROQ_API_KEY"),
    reason="Set RUN_GROQ_LIVE_TESTS=1 and GROQ_API_KEY to run live Groq checks",
)
def test_live_groq_phishing_answer():
    answer = llm_client.generate_answer(
        "What is phishing?", "Phishing is a deceptive message designed to steal information."
    )
    assert answer.strip()
    assert "phish" in answer.lower()

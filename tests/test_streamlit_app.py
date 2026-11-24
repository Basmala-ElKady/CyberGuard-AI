from pathlib import Path
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from src import rag_pipeline
from src.llm_client import LLMRequestError


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_chat_keeps_answers_sources_and_errors_across_reruns(monkeypatch):
    pipeline = Mock()
    pipeline.ask.side_effect = [
        {
            "answer": "MFA adds another sign-in check.",
            "sources": [
                {
                    "title": "MFA Guide",
                    "publisher": "CISA",
                    "source_url": "https://example.com/mfa",
                    "similarity_score": 0.0,
                },
                {"title": "Identity Guide", "publisher": "NIST"},
            ],
        },
        LLMRequestError("Groq rate limit reached; try again later."),
    ]
    create_pipeline = Mock(return_value=pipeline)
    monkeypatch.setattr(rag_pipeline, "RAGPipeline", create_pipeline)

    app = AppTest.from_file(str(APP_PATH)).run()
    assert not app.exception
    assert not app.chat_message
    create_pipeline.assert_not_called()

    app.chat_input[0].set_value("   ").run()
    assert not app.chat_message
    create_pipeline.assert_not_called()

    app.chat_input[0].set_value("  What is MFA?  ").run()
    assert not app.exception
    assert [message.name for message in app.chat_message] == ["user", "assistant"]
    assert app.chat_message[0].text[0].value == "What is MFA?"
    assert app.chat_message[1].markdown[0].value == "MFA adds another sign-in check."
    sources = app.expander[0]
    assert sources.label == "Retrieved sources"
    assert [item.value for item in sources.text] == ["MFA Guide · CISA", "Identity Guide · NIST"]
    assert [item.value for item in sources.caption] == ["Cosine similarity: 0.000"]
    assert sources.get("link_button")[0].proto.url == "https://example.com/mfa"
    create_pipeline.assert_called_once_with(chunks_path=APP_PATH.with_name("chunks.jsonl"))
    pipeline.ask.assert_called_once_with("What is MFA?")

    app.run()
    assert len(app.chat_message) == 2
    pipeline.ask.assert_called_once_with("What is MFA?")

    app.chat_input[0].set_value("How can I enable MFA?").run()
    assert not app.exception
    assert len(app.chat_message) == 4
    assert app.chat_message[3].error[0].value == "Groq rate limit reached; try again later."

    app.run()
    assert len(app.chat_message) == 4
    assert len(app.expander) == 1
    assert len(app.error) == 1
    assert pipeline.ask.call_count == 2
    assert create_pipeline.call_count == 1

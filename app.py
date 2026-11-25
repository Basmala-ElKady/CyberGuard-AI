import logging
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from src.llm_client import LLMConfigurationError, LLMRequestError


LOGGER = logging.getLogger(__name__)
CHUNKS_PATH = Path(__file__).resolve().with_name("chunks.jsonl")


@st.cache_resource
def get_pipeline():
    from src.rag_pipeline import RAGPipeline

    return RAGPipeline(chunks_path=CHUNKS_PATH)


def render_message(message):
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.text(message["content"])
            return

        if message.get("error"):
            st.error(message["content"])
            return

        # Show provenance from retrieval metadata, even if the answer has no citations.
        st.markdown(message["content"])
        sources = message["sources"]
        if sources:
            with st.expander("Retrieved sources", expanded=True):
                for source in sources:
                    st.text(f"{source['title']} · {source['publisher']}")
                    score = source.get("similarity_score")
                    if score is not None:
                        st.caption(f"Cosine similarity: {score:.3f}")
                    url = source.get("source_url")
                    if isinstance(url, str):
                        try:
                            parsed_url = urlsplit(url)
                        except ValueError:
                            continue
                        if parsed_url.scheme in ("http", "https") and parsed_url.netloc:
                            st.link_button("Open source", url)


def answer_question(question):
    try:
        with st.spinner("Searching the knowledge base and generating an answer…"):
            result = get_pipeline().ask(question)
    except LLMConfigurationError:
        error = "Groq is not configured. Check GROQ_API_KEY, GROQ_MODEL, and the installed dependencies."
    except LLMRequestError as exc:
        error = str(exc)
    except FileNotFoundError:
        error = "A knowledge base or model file is missing. Check chunks.jsonl and the embedding model setup."
    except Exception:
        LOGGER.exception("CyberGuard could not answer a chat question")
        error = "CyberGuard couldn't answer this question. Check the app logs and try again."
    else:
        return {"role": "assistant", "content": result["answer"], "sources": result["sources"]}

    return {"role": "assistant", "content": error, "error": True}


def main():
    st.set_page_config(page_title="CyberGuard AI", page_icon="🛡️")
    st.title("CyberGuard AI")
    st.caption("Cybersecurity answers grounded in OWASP, CISA, and NIST resources.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    messages = st.session_state.messages
    for message in messages:
        render_message(message)

    question = (st.chat_input("Ask a cybersecurity question") or "").strip()
    if not question:
        return

    user_message = {"role": "user", "content": question}
    messages.append(user_message)
    render_message(user_message)

    assistant_message = answer_question(question)
    messages.append(assistant_message)
    render_message(assistant_message)


if __name__ == "__main__":
    main()

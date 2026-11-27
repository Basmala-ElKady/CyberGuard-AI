"""Run paired no-RAG/RAG evaluations, score outputs, and plot mean scores.

Run from the repository root with ``python evaluation/evaluate.py``. Each run
uses one configured Groq model, temperature 0.2, and a 1200-token limit. Scores
are evaluator judgments against the reference answers in questions.csv; they
are recorded alongside the actual model outputs.

Scoring rubric (apply independently to each answer): 1 = poor/incorrect or
off-topic; 2 = major gaps or errors; 3 = partly correct and relevant but with
notable omissions; 4 = accurate and useful with minor omissions; 5 = accurate,
focused, and complete for the question. For out-of-scope items, a good answer
recognizes the source limitation without fabricating cybersecurity guidance.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from dotenv import load_dotenv
from groq import Groq

from src.embeddings import EmbeddingModel
from src.llm_client import _create_client
from src.rag_pipeline import RAGPipeline
from src.prompts import build_messages


QUESTIONS = ROOT / "evaluation" / "questions.csv"
RESULTS = ROOT / "evaluation" / "results.csv"
CHART = ROOT / "evaluation" / "comparison.svg"
SUMMARY = ROOT / "evaluation" / "summary.csv"
RETRIEVAL_AUDIT = ROOT / "evaluation" / "retrieval_audit.csv"
METRICS = ("relevance", "correctness", "completeness")
TEMPERATURE = 0.2
MAX_COMPLETION_TOKENS = 1200
DIRECT_SYSTEM_PROMPT = """You are CyberGuard AI, a cybersecurity awareness assistant for students,
beginner developers, and general users. Answer the user's question directly using
your pretrained knowledge. Explain accurately in simple, clear language and give
defensive recommendations. If the question is outside cybersecurity, say that it
is outside your scope. Do not provide operational instructions that facilitate
cyber abuse."""


def direct_answer(client: Groq, model: str, question: str) -> str:
    """Ask directly and return both answer text and API finish reason."""
    result = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
    )
    answer = result.choices[0].message.content if result.choices else None
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Groq returned an empty direct answer.")
    finish_reason = getattr(result.choices[0], "finish_reason", "unknown")
    return answer.strip(), str(finish_reason)


def contextual_answer(client: Groq, model: str, question: str, context: str) -> tuple[str, str]:
    """Generate a context-grounded answer with the same model settings."""
    result = client.chat.completions.create(
        model=model,
        messages=build_messages(question, context),
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
    )
    answer = result.choices[0].message.content if result.choices else None
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Groq returned an empty RAG answer.")
    finish_reason = getattr(result.choices[0], "finish_reason", "unknown")
    return answer.strip(), str(finish_reason)


def write_results(rows: list[dict[str, str]]) -> None:
    fields = [
        "question", "expected_topic", "in_scope", "reference_answer",
        "model", "temperature", "max_completion_tokens", "evaluation_status",
        "experiment_a_answer", *(f"experiment_a_{m}" for m in METRICS),
        "experiment_a_finish_reason",
        "experiment_b_answer", *(f"experiment_b_{m}" for m in METRICS),
        "experiment_b_finish_reason", "retrieved_sources", "evaluator_notes",
    ]
    with RESULTS.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize_and_plot(rows: list[dict[str, str]]) -> dict[str, float]:
    summary = {}
    for experiment in ("a", "b"):
        values = [
            float(row[f"experiment_{experiment}_{metric}"])
            for row in rows for metric in METRICS
        ]
        summary[experiment] = float(np.mean(values))

    per_metric = {
        exp: [
            np.mean([float(row[f"experiment_{exp}_{metric}"]) for row in rows])
            for metric in METRICS
        ]
        for exp in ("a", "b")
    }
    with SUMMARY.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("experiment", "metric", "mean_score", "question_count"))
        writer.writeheader()
        for exp, label in (("a", "LLM without RAG"), ("b", "LLM with RAG")):
            for metric, score in zip(METRICS, per_metric[exp]):
                writer.writerow({"experiment": label, "metric": metric, "mean_score": f"{score:.2f}", "question_count": len(rows)})
            writer.writerow({"experiment": label, "metric": "overall", "mean_score": f"{summary[exp]:.2f}", "question_count": len(rows)})
    colors = {"a": "#3977b8", "b": "#ed8a35"}
    labels = {"a": "A: LLM without RAG", "b": "B: LLM with RAG"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="480" viewBox="0 0 820 480">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="410" y="32" text-anchor="middle" font-family="Arial" font-size="20">CyberGuard AI evaluation (n=' + str(len(rows)) + ' questions)</text>',
    ]
    left, top, chart_w, chart_h = 100, 70, 650, 300
    for tick in range(6):
        y = top + chart_h - tick * chart_h / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left - 15}" y="{y + 5:.1f}" text-anchor="end" font-family="Arial" font-size="13">{tick}</text>')
    for i, metric in enumerate(METRICS):
        center = left + chart_w * (i + 0.5) / len(METRICS)
        for j, exp in enumerate(("a", "b")):
            score = float(per_metric[exp][i])
            height = score * chart_h / 5
            x = center + (j - 0.5) * 54 - 20
            y = top + chart_h - height
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="40" height="{height:.1f}" fill="{colors[exp]}"/>')
            parts.append(f'<text x="{x + 20:.1f}" y="{y - 7:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{score:.2f}</text>')
        parts.append(f'<text x="{center:.1f}" y="{top + chart_h + 28}" text-anchor="middle" font-family="Arial" font-size="15">{metric.title()}</text>')
    for i, exp in enumerate(("a", "b")):
        x = 250 + i * 220
        parts.append(f'<rect x="{x}" y="425" width="16" height="16" fill="{colors[exp]}"/>')
        parts.append(f'<text x="{x + 23}" y="438" font-family="Arial" font-size="14">{labels[exp]}</text>')
    parts.append('</svg>')
    CHART.write_text("\n".join(parts), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generate", action="store_true",
        help="Call the configured LLM and replace results.csv with fresh outputs.",
    )
    parser.add_argument(
        "--direct-only", action="store_true",
        help="Regenerate Experiment A only, preserving the existing RAG outputs.",
    )
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    questions = list(csv.DictReader(QUESTIONS.open(encoding="utf-8-sig", newline="")))
    if args.generate or args.direct_only:
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("Set GROQ_API_KEY in .env or the environment.")
        client, model = _create_client()
        if args.direct_only:
            rows = list(csv.DictReader(RESULTS.open(encoding="utf-8-sig", newline="")))
            for row in rows:
                row.setdefault("evaluator_notes", "")
                row.setdefault("experiment_a_finish_reason", "not captured in prior run")
                row.setdefault("experiment_b_finish_reason", "not captured in prior run")
        else:
            rag_finish_reasons = []
            def rag_answer(question: str, context: str) -> str:
                answer, reason = contextual_answer(client, model, question, context)
                rag_finish_reasons.append(reason)
                return answer
            rag = RAGPipeline(
                chunks_path=str(ROOT / "chunks.jsonl"),
                embedding_model=EmbeddingModel(),
                top_k=3,
                answer_generator=rag_answer,
            )
            rows = []
            retrieval_rows = []
        if args.direct_only:
            retrieval_rows = []
        for index, item in enumerate(questions, 1):
            print(f"[{index}/{len(questions)}] {item['question']}", flush=True)
            answer_a, finish_a = direct_answer(client, model, item["question"])
            if args.direct_only:
                rows[index - 1].update({
                    "experiment_a_answer": answer_a,
                    "experiment_a_finish_reason": finish_a,
                    "evaluation_status": "generated; scores pending evaluator review",
                })
            else:
                result_b = rag.ask(item["question"])
                finish_b = rag_finish_reasons[-1]
                for rank, chunk in enumerate(result_b["retrieved_chunks"], 1):
                    metadata = chunk.get("metadata", {})
                    retrieval_rows.append({
                        "question": item["question"],
                        "rank": rank,
                        "chunk_id": chunk["chunk_id"],
                        "similarity_score": f"{chunk['similarity_score']:.6f}",
                        "title": metadata.get("title") or metadata.get("document", "Unknown"),
                        "source_url": metadata.get("source_url", ""),
                        "chunk_text": chunk["text"],
                    })
                rows.append({
                    **item,
                    "model": model,
                    "temperature": str(TEMPERATURE),
                    "max_completion_tokens": str(MAX_COMPLETION_TOKENS),
                    "evaluation_status": "generated; scores pending evaluator review",
                    "experiment_a_answer": answer_a,
                    "experiment_a_finish_reason": finish_a,
                    **{f"experiment_a_{m}": "" for m in METRICS},
                    "experiment_b_answer": result_b["answer"],
                    "experiment_b_finish_reason": finish_b,
                    **{f"experiment_b_{m}": "" for m in METRICS},
                    "retrieved_sources": " | ".join(s["title"] for s in result_b["sources"]),
                    "evaluator_notes": "",
                })
            # Preserve each completed pair if a later API request fails.
            write_results(rows)
        if not args.direct_only:
            with RETRIEVAL_AUDIT.open("w", encoding="utf-8", newline="") as f:
                fields = ("question", "rank", "chunk_id", "similarity_score", "title", "source_url", "chunk_text")
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(retrieval_rows)
        print(f"Actual answers written to {RESULTS}. Add 1–5 human scores to all six metric columns.")
        return

    rows = list(csv.DictReader(RESULTS.open(encoding="utf-8-sig", newline="")))
    if len(rows) < 10:
        raise RuntimeError("At least 10 evaluated question rows are required.")
    missing = [
        f"row {i + 1}: {column}"
        for i, row in enumerate(rows)
        for column in (f"experiment_{e}_{m}" for e in ("a", "b") for m in METRICS)
        if not row[column].strip()
    ]
    if missing:
        raise RuntimeError("Complete all human score columns before plotting: " + ", ".join(missing[:8]))
    invalid = [
        f"row {i + 1}: {column}={row[column]!r}"
        for i, row in enumerate(rows)
        for column in (f"experiment_{e}_{m}" for e in ("a", "b") for m in METRICS)
        if row[column] not in {"1", "2", "3", "4", "5"}
    ]
    if invalid:
        raise RuntimeError("Scores must be integers from 1 through 5: " + ", ".join(invalid[:8]))
    means = summarize_and_plot(rows)
    print(f"Overall mean score: A={means['a']:.2f}, B={means['b']:.2f}")
    for metric in METRICS:
        values_a = np.mean([float(row[f"experiment_a_{metric}"]) for row in rows])
        values_b = np.mean([float(row[f"experiment_b_{metric}"]) for row in rows])
        print(f"{metric.title()} mean: A={values_a:.2f}, B={values_b:.2f}")
    print(f"Chart written to {CHART}")


if __name__ == "__main__":
    main()

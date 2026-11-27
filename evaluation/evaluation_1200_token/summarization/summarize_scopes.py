"""Calculate full, in-scope, and out-of-scope means from recorded scores.

This script only reads results.csv. It does not call the model or alter scores.
Run from the repository root with ``python evaluation/summarize_scopes.py``.
"""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "evaluation"
RESULTS = EVALUATION / "results.csv"
METRICS = ("relevance", "correctness", "completeness")
EXPERIMENTS = (
    ("a", "LLM without RAG"),
    ("b", "LLM with RAG"),
)


def read_results() -> list[dict[str, str]]:
    with RESULTS.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 12:
        raise ValueError(f"Expected the existing 12 evaluated questions; found {len(rows)}.")
    for row_number, row in enumerate(rows, start=1):
        if row.get("in_scope") not in {"yes", "no"}:
            raise ValueError(f"Row {row_number} has invalid in_scope value {row.get('in_scope')!r}.")
        for experiment, _ in EXPERIMENTS:
            for metric in METRICS:
                field = f"experiment_{experiment}_{metric}"
                if row.get(field) not in {"1", "2", "3", "4", "5"}:
                    raise ValueError(f"Row {row_number} has invalid recorded score in {field}.")
    if sum(row["in_scope"] == "yes" for row in rows) != 11:
        raise ValueError("Expected 11 in-scope questions.")
    if sum(row["in_scope"] == "no" for row in rows) != 1:
        raise ValueError("Expected one out-of-scope question.")
    return rows


def summarize(rows: list[dict[str, str]], output: Path) -> dict[str, dict[str, float]]:
    if not rows:
        raise ValueError(f"Cannot summarize an empty slice: {output.name}")
    means: dict[str, dict[str, float]] = {}
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("experiment", "metric", "mean_score", "question_count"),
        )
        writer.writeheader()
        for experiment, label in EXPERIMENTS:
            metric_means = {
                metric: sum(float(row[f"experiment_{experiment}_{metric}"]) for row in rows) / len(rows)
                for metric in METRICS
            }
            metric_means["overall"] = sum(metric_means.values()) / len(METRICS)
            means[experiment] = metric_means
            for metric in (*METRICS, "overall"):
                writer.writerow({
                    "experiment": label,
                    "metric": metric,
                    "mean_score": f"{metric_means[metric]:.2f}",
                    "question_count": len(rows),
                })
    return means


def write_chart(means: dict[str, dict[str, float]], question_count: int, output: Path) -> None:
    metrics = (*METRICS, "overall")
    colors = {"a": "#3977b8", "b": "#ed8a35"}
    labels = {"a": "A: LLM without RAG", "b": "B: LLM with RAG"}
    width, height = 960, 480
    left, top, chart_width, chart_height = 90, 70, 800, 300
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="480" y="32" text-anchor="middle" font-family="Arial" font-size="20">In-scope cybersecurity evaluation (n={question_count})</text>',
        '<text x="24" y="220" transform="rotate(-90 24 220)" text-anchor="middle" font-family="Arial" font-size="14">Mean score (1–5)</text>',
    ]
    for tick in range(6):
        y = top + chart_height - tick * chart_height / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_width}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left - 14}" y="{y + 5:.1f}" text-anchor="end" font-family="Arial" font-size="13">{tick}</text>')
    for index, metric in enumerate(metrics):
        center = left + chart_width * (index + 0.5) / len(metrics)
        for offset, experiment in enumerate(("a", "b")):
            score = means[experiment][metric]
            bar_height = score * chart_height / 5
            x = center + (offset - 0.5) * 54 - 20
            y = top + chart_height - bar_height
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="40" height="{bar_height:.1f}" fill="{colors[experiment]}"/>')
            parts.append(f'<text x="{x + 20:.1f}" y="{y - 7:.1f}" text-anchor="middle" font-family="Arial" font-size="12">{score:.2f}</text>')
        parts.append(f'<text x="{center:.1f}" y="{top + chart_height + 28}" text-anchor="middle" font-family="Arial" font-size="14">{metric.title()}</text>')
    for index, experiment in enumerate(("a", "b")):
        x = 310 + index * 250
        parts.append(f'<rect x="{x}" y="425" width="16" height="16" fill="{colors[experiment]}"/>')
        parts.append(f'<text x="{x + 24}" y="438" font-family="Arial" font-size="14">{labels[experiment]}</text>')
    parts.append("</svg>")
    output.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    rows = read_results()
    all_means = summarize(rows, EVALUATION / "summary_all.csv")
    in_scope = [row for row in rows if row["in_scope"] == "yes"]
    out_of_scope = [row for row in rows if row["in_scope"] == "no"]
    in_scope_means = summarize(in_scope, EVALUATION / "summary_in_scope.csv")
    summarize(out_of_scope, EVALUATION / "summary_out_of_scope.csv")
    write_chart(in_scope_means, len(in_scope), EVALUATION / "comparison_in_scope.svg")
    for experiment, label in EXPERIMENTS:
        print(f"{label} all-12 overall: {all_means[experiment]['overall']:.2f}")
        print(f"{label} in-scope overall: {in_scope_means[experiment]['overall']:.2f}")


if __name__ == "__main__":
    main()

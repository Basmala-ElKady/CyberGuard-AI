import json
from pathlib import Path


def load_chunks(file_path="chunks.jsonl"):
    """
    Load document chunks from a JSON Lines file.
    Each line must contain chunk_id, text, and metadata.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Chunks file not found: {path}")

    chunks = []

    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from exc

            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Chunk on line {line_number} must be a JSON object."
                )

            if not isinstance(chunk.get("chunk_id"), str):
                raise ValueError(
                    f"Missing or invalid chunk_id on line {line_number}."
                )

            if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise ValueError(
                    f"Missing or empty text on line {line_number}."
                )

            if not isinstance(chunk.get("metadata"), dict):
                raise ValueError(
                    f"Missing or invalid metadata on line {line_number}."
                )

            chunks.append(chunk)

    if not chunks:
        raise ValueError("The chunks file contains no valid chunks.")

    return chunks

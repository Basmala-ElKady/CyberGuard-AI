"""Load CyberGuard TXT files and write metadata-preserving word chunks."""

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

_WORD = re.compile(r"\S+")


def clean_text(text):
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\u00ad", "").replace("\u200b", "")
    return normalized.strip("\r\n").rstrip()


def load_documents(root):
    with (root / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"document", "file"}.intersection(reader.fieldnames or ()):
            raise ValueError("The manifest needs a 'document' or 'file' filename column.")
        records = []
        for row in reader:
            document = (row.get("document") or "").strip()
            filename = (row.get("file") or "").strip()
            if document and filename and document != filename:
                raise ValueError(f"Conflicting filenames on manifest line {reader.line_num}.")
            row["document"] = document or filename
            records.append(row)
    expected = Counter(row["document"] for row in records)
    paths = {path.name: path for path in (root / "knowledge_base").glob("*.txt")}
    if set(expected) != set(paths) or any(count != 1 for count in expected.values()):
        raise ValueError("The manifest must list every TXT document exactly once.")

    for record in records:
        path = paths[record["document"]]
        header, separator, body = path.read_text(encoding="utf-8-sig").partition("\n\n")
        if not separator or f"Source URL: {record['source_url']}" not in header.splitlines():
            raise ValueError(f"Missing or mismatched source URL in {path.name}")
        content = clean_text(body)
        if not content:
            raise ValueError(f"Missing document body in {path.name}")
        yield record, content


def chunk_document(record, text, size=500, overlap=50):
    if not 0 <= overlap < size:
        raise ValueError("Use a positive chunk size with 0 <= overlap < chunk size.")
    words = list(_WORD.finditer(text))
    start, index = 0, 1
    minimum_new_words = min(overlap, size - overlap)
    while start < len(words):
        end = min(start + size, len(words))
        remaining = len(words) - end
        if 0 < remaining < minimum_new_words:
            # Move a few words into the final chunk without changing the overlap.
            end -= minimum_new_words - remaining
        first_character = words[start].start()
        line_start = text.rfind("\n", 0, first_character) + 1
        if not text[line_start:first_character].strip():
            first_character = line_start
        yield {
            "chunk_id": f"{record['document']}:{index}",
            "word_start": start,
            "word_end": end,
            "text": text[first_character:words[end - 1].end()],
            "metadata": record,
        }
        if end == len(words):
            break
        start = end - overlap
        index += 1


def chunk_documents(documents, *, chunk_size=500, overlap=50):
    """Return chunks from the (metadata, text) pairs yielded by load_documents."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Use a positive chunk size with 0 <= overlap < chunk size.")

    chunks = []
    for metadata, text in documents:
        filename = metadata.get("document") or metadata.get("file")
        if not filename or not (metadata.get("source_url") or "").strip():
            raise ValueError("Each document needs a filename and source_url.")
        if not metadata.get("document"):
            metadata = {**metadata, "document": filename}
        chunks.extend(chunk_document(metadata, text, chunk_size, overlap))
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=Path("chunks.jsonl"))
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()
    if not 0 <= args.overlap < args.chunk_size:
        parser.error("Use a positive chunk size with 0 <= overlap < chunk size.")
    chunks = chunk_documents(
        load_documents(args.root), chunk_size=args.chunk_size, overlap=args.overlap
    )
    with args.output.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    counts = Counter(chunk["metadata"]["document"] for chunk in chunks)
    print(f"{len(counts)} documents, {len(chunks)} chunks, "
          f"{sum(count > 1 for count in counts.values())} multi-chunk documents")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_PATH = ROOT / "data" / "processed" / "documents.jsonl"
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
SUMMARY_PATH = ROOT / "data" / "processed" / "chunks_summary.json"

MAX_CHARS = 1200
OVERLAP = 200


def infer_section_label(heading: str | None) -> str:
    if not heading:
        return "general"
    text = heading.lower()
    if any(phrase in text for phrase in ["treatment", "treat", "therapy", "medicine", "surgery", "laser"]):
        return "treatment"
    if any(phrase in text for phrase in ["symptom", "sign"]):
        return "symptoms"
    if any(phrase in text for phrase in ["risk", "at risk", "cause", "prevent"]):
        return "risk"
    if any(phrase in text for phrase in ["diagnosis", "diagnose", "check", "exam", "test", "testing", "screen"]):
        return "diagnosis"
    if any(phrase in text for phrase in ["what is", "types of", "overview", "at a glance"]):
        return "overview"
    if any(phrase in text for phrase in ["research", "latest research"]):
        return "research"
    return "general"


def is_boilerplate(paragraph: str) -> bool:
    text = paragraph.strip().lower()
    boilerplate_prefixes = (
        "last updated:",
        "information specialists can answer your questions",
        "the national eye institute does not diagnose",
        "english:",
        "spanish:",
    )
    boilerplate_exact = {
        "get flyers, booklets, and other resources to print or download",
    }
    return text.startswith(boilerplate_prefixes) or text in boilerplate_exact


def is_heading(paragraph: str) -> bool:
    text = paragraph.strip()
    if not text:
        return False
    if len(text) > 90:
        return False
    if text.endswith("?"):
        return True
    if text.lower().startswith(("at a glance:", "what's the ", "what are ", "how will ", "how can ", "when to ", "featured resource:")):
        return True
    words = text.split()
    if len(words) <= 8 and all(word[:1].isupper() for word in words if word[:1].isalpha()):
        return True
    return False


def split_long_paragraph(paragraph: str, max_chars: int, overlap: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                pieces.append(current)
            if len(sentence) <= max_chars:
                current = sentence
            else:
                start = 0
                while start < len(sentence):
                    end = start + max_chars
                    piece = sentence[start:end].strip()
                    if piece:
                        pieces.append(piece)
                    start = end - overlap
                current = ""

    if current:
        pieces.append(current)
    return pieces


def build_sections(paragraphs: list[str]) -> list[tuple[str | None, list[str]]]:
    sections: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    current_body: list[str] = []

    for paragraph in paragraphs:
        if is_boilerplate(paragraph):
            continue
        if is_heading(paragraph):
            if current_heading is not None or current_body:
                sections.append((current_heading, current_body))
            current_heading = paragraph
            current_body = []
        else:
            current_body.append(paragraph)

    if current_heading is not None or current_body:
        sections.append((current_heading, current_body))
    return sections


def split_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP) -> list[str]:
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    sections = build_sections(paragraphs)
    chunks: list[str] = []

    for heading, body in sections:
        if not body:
            if heading:
                chunks.append(heading)
            continue

        current_parts: list[str] = [heading] if heading else []
        current_len = len(heading) + 2 if heading else 0

        for paragraph in body:
            candidates = [paragraph] if len(paragraph) <= max_chars else split_long_paragraph(paragraph, max_chars, overlap)
            for candidate in candidates:
                separator = 2 if current_parts else 0
                if current_len + len(candidate) + separator <= max_chars:
                    current_parts.append(candidate)
                    current_len += len(candidate) + separator
                else:
                    if current_parts:
                        chunks.append("\n\n".join(current_parts).strip())
                    current_parts = [heading, candidate] if heading else [candidate]
                    current_len = sum(len(part) for part in current_parts) + max(0, (len(current_parts) - 1) * 2)

        if current_parts:
            chunks.append("\n\n".join(current_parts).strip())

    return chunks


def main() -> int:
    documents = [
        json.loads(line)
        for line in DOCUMENTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    chunk_count = 0
    with CHUNKS_PATH.open("w", encoding="utf-8") as handle:
        for doc in documents:
            sections = build_sections([part.strip() for part in doc["text"].split("\n\n") if part.strip()])
            chunk_idx = 0
            for heading, body in sections:
                section_label = infer_section_label(heading or doc["title"])
                section_text = "\n\n".join(([heading] if heading else []) + body).strip()
                if not section_text:
                    continue
                for chunk_text in split_text(section_text):
                    chunk = {
                        "chunk_id": f"{doc['doc_id']}::chunk_{chunk_idx:03d}",
                        "doc_id": doc["doc_id"],
                        "title": doc["title"],
                        "text": chunk_text,
                        "topic": doc["topic"],
                        "publisher": doc["publisher"],
                        "document_kind": doc["document_kind"],
                        "source_url": doc["source_url"],
                        "section": section_label,
                        "section_heading": heading,
                    }
                    handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    chunk_count += 1
                    chunk_idx += 1

    SUMMARY_PATH.write_text(
        json.dumps(
            {
                "documents": len(documents),
                "chunks": chunk_count,
                "max_chars": MAX_CHARS,
                "overlap": OVERLAP,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {chunk_count} chunks to {CHUNKS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

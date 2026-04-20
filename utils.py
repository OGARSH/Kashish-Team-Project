"""Utility helpers for the AI Tutor RAG application."""

from __future__ import annotations

import hashlib
from typing import Iterable, List


def hash_uploaded_files(files: Iterable) -> str:
    """Create a stable hash from uploaded files to detect when content changes."""
    hasher = hashlib.sha256()
    for file in files:
        hasher.update(file.name.encode("utf-8"))
        data = file.getvalue()
        hasher.update(data)
    return hasher.hexdigest()


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks using simple character windows."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    clean_text = " ".join(text.split())
    if not clean_text:
        return []

    chunks: List[str] = []
    step = chunk_size - chunk_overlap

    for i in range(0, len(clean_text), step):
        chunk = clean_text[i : i + chunk_size]
        if chunk:
            chunks.append(chunk)

    return chunks


def format_context(chunks: List[str], max_chars: int = 4500) -> str:
    """Join retrieved chunks while keeping context under a character budget."""
    selected = []
    total = 0
    for idx, chunk in enumerate(chunks, start=1):
        labeled = f"[Chunk {idx}] {chunk}"
        if total + len(labeled) > max_chars:
            break
        selected.append(labeled)
        total += len(labeled)

    return "\n\n".join(selected)

"""Splits text into overlapping fixed-size character windows.

A character sliding window rather than a sentence/token splitter — no
tokenizer dependency, and good enough for retrieval over prose/source files
where a chunk boundary landing mid-sentence costs little.
"""

from __future__ import annotations


def chunk_text(text: str, *, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks.

    Args:
        text: The text to split.
        chunk_size: Maximum characters per chunk.
        overlap: Characters shared between consecutive chunks, so a passage
            spanning a boundary still appears whole in at least one chunk.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start += step
    return chunks

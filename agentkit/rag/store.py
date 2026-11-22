"""A vector store written out by hand: a list of embedded chunks and a
brute-force cosine-similarity search over them. No FAISS/Chroma/numpy — at
the scale of a handful of personal repos, a linear scan in pure Python is
fast enough, and keeping it dependency-free keeps the mechanics visible.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str
    vector: list[float]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class VectorStore:
    chunks: list[Chunk] = field(default_factory=list)

    def add(self, chunk: Chunk) -> None:
        self.chunks.append(chunk)

    def add_many(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)

    def search(self, query_vector: list[float], *, top_k: int = 4) -> list[tuple[Chunk, float]]:
        """Return the `top_k` chunks most similar to `query_vector`, highest first."""
        scored = [(chunk, _cosine_similarity(query_vector, chunk.vector)) for chunk in self.chunks]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [{"text": c.text, "source": c.source, "vector": c.vector} for c in self.chunks]
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk(text=d["text"], source=d["source"], vector=d["vector"]) for d in payload]
        return cls(chunks=chunks)

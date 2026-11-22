"""Embedding via Ollama's `/api/embed` — the same `Client` used for chat,
just a different endpoint. `nomic-embed-text` is a ~274MB embedding-only
model, separate from whatever chat model `agent.py` talks to.
"""

from __future__ import annotations

from typing import Any, Sequence

DEFAULT_EMBED_MODEL = "nomic-embed-text"


def embed_texts(client: Any, model: str, texts: Sequence[str]) -> list[list[float]]:
    """Embed a batch of texts, preserving input order.

    Args:
        client: An `ollama.Client` (or anything exposing `.embed(model, input)`).
        model: The embedding model tag (must already be pulled).
        texts: Texts to embed.
    """
    if not texts:
        return []
    response = client.embed(model=model, input=list(texts))
    return list(response.embeddings)

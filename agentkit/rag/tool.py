"""The `search_knowledge` tool: embeds the query and returns the top-k most
similar chunks from the on-disk vector index, each tagged with its source.

A tool function's signature is what the model sees and fills in — it can't
carry a client or model name as an argument. `configure_retrieval` injects
those once at startup (same idea as `memory.py`'s module-level
`MEMORY_FILE`), and the tool reads from module state afterward.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..tool import tool
from .embed import DEFAULT_EMBED_MODEL, embed_texts
from .store import VectorStore

DEFAULT_INDEX_PATH = Path.cwd() / "workspace" / "rag_index.json"

_client: Any = None
_embed_model: str = DEFAULT_EMBED_MODEL
_store: VectorStore | None = None


def configure_retrieval(
    client: Any,
    *,
    embed_model: str = DEFAULT_EMBED_MODEL,
    index_path: Path = DEFAULT_INDEX_PATH,
) -> None:
    """Wire the embedding client/model and load the on-disk index, if any.
    Call once at startup, before the tool is ever invoked."""
    global _client, _embed_model, _store
    _client = client
    _embed_model = embed_model
    _store = VectorStore.load(index_path) if index_path.exists() else VectorStore()


@tool
def search_knowledge(query: str, top_k: int = 4) -> str:
    """Search the indexed knowledge base for passages relevant to a query.

    Args:
        query: What to search for.
        top_k: Maximum number of passages to return.
    """
    if _client is None or _store is None:
        raise RuntimeError("search_knowledge used before configure_retrieval() was called")
    if not _store.chunks:
        return "The knowledge base is empty — build an index first with scripts/build_index.py."

    [query_vector] = embed_texts(_client, _embed_model, [query])
    results = _store.search(query_vector, top_k=top_k)
    if not results:
        return "No relevant passages found."
    return "\n\n".join(f"[{chunk.source}]\n{chunk.text}" for chunk, _score in results)

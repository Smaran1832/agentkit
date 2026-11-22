"""Tests for the RAG package: chunking, the vector store, index building, and
the search_knowledge tool — all against fake embedding clients, no local
Ollama server or model download needed.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from agentkit.rag.chunking import chunk_text
from agentkit.rag.index import build_index
from agentkit.rag.store import Chunk, VectorStore
from agentkit.rag.tool import configure_retrieval, search_knowledge


class FakeEmbedClient:
    """Returns a deterministic vector per text: a one-hot on whichever of
    `vocab` the text contains, so similarity ranking is predictable without
    a real embedding model."""

    def __init__(self, vocab: list[str]):
        self.vocab = vocab
        self.calls: list[dict] = []

    def embed(self, *, model: str, input: list[str]):
        self.calls.append({"model": model, "input": input})
        vectors = []
        for text in input:
            vectors.append([1.0 if word in text else 0.0 for word in self.vocab])
        return SimpleNamespace(embeddings=vectors)


# ---- chunking ----


def test_chunk_text_splits_long_text_with_overlap():
    text = "a" * 10 + "b" * 10 + "c" * 10  # 30 chars
    chunks = chunk_text(text, chunk_size=20, overlap=5)

    assert chunks[0] == "a" * 10 + "b" * 10
    # second chunk starts 15 chars in (step = 20 - 5), so overlaps the first
    assert chunks[1] == text[15:30]


def test_chunk_text_empty_input_returns_no_chunks():
    assert chunk_text("   ") == []


def test_chunk_text_short_text_is_a_single_chunk():
    assert chunk_text("hello", chunk_size=800, overlap=150) == ["hello"]


def test_chunk_text_rejects_overlap_not_smaller_than_chunk_size():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=10, overlap=10)


# ---- vector store ----


def test_vector_store_search_ranks_by_cosine_similarity():
    store = VectorStore()
    store.add(Chunk(text="about cats", source="a.md", vector=[1.0, 0.0]))
    store.add(Chunk(text="about dogs", source="b.md", vector=[0.0, 1.0]))
    store.add(Chunk(text="about cats too", source="c.md", vector=[0.9, 0.1]))

    results = store.search([1.0, 0.0], top_k=2)

    assert [chunk.source for chunk, _score in results] == ["a.md", "c.md"]


def test_vector_store_search_respects_top_k():
    store = VectorStore()
    for i in range(5):
        store.add(Chunk(text=str(i), source=f"{i}.md", vector=[float(i)]))

    assert len(store.search([0.0], top_k=2)) == 2


def test_vector_store_save_and_load_roundtrip(tmp_path: Path):
    store = VectorStore()
    store.add(Chunk(text="hello", source="a.md", vector=[0.1, 0.2]))
    path = tmp_path / "index.json"

    store.save(path)
    loaded = VectorStore.load(path)

    assert len(loaded.chunks) == 1
    assert loaded.chunks[0].text == "hello"
    assert loaded.chunks[0].source == "a.md"
    assert loaded.chunks[0].vector == [0.1, 0.2]


# ---- index building ----


def test_build_index_chunks_and_embeds_matching_files(tmp_path: Path):
    (tmp_path / "notes.md").write_text("alpha content", encoding="utf-8")
    (tmp_path / "ignore.bin").write_bytes(b"\x00\x01")
    skip_dir = tmp_path / "node_modules"
    skip_dir.mkdir()
    (skip_dir / "lib.md").write_text("beta content", encoding="utf-8")

    client = FakeEmbedClient(vocab=["alpha", "beta"])
    store = build_index(client, [tmp_path], model="fake-embed")

    assert len(store.chunks) == 1
    assert store.chunks[0].text == "alpha content"
    assert store.chunks[0].source.endswith("notes.md")


def test_build_index_skips_unreadable_binary_files(tmp_path: Path):
    (tmp_path / "data.py").write_bytes(b"\xff\xfe\x00\x01")  # invalid utf-8

    client = FakeEmbedClient(vocab=[])
    store = build_index(client, [tmp_path])

    assert store.chunks == []


# ---- search_knowledge tool ----


def test_search_knowledge_returns_formatted_top_matches():
    store = VectorStore()
    store.add(Chunk(text="QRS detection uses Pan-Tompkins", source="ecg-qrs/README.md", vector=[1.0, 0.0]))
    store.add(Chunk(text="unrelated note", source="other.md", vector=[0.0, 1.0]))

    client = FakeEmbedClient(vocab=["QRS", "unrelated"])
    configure_retrieval(client, embed_model="fake-embed", index_path=Path("does-not-exist.json"))
    # configure_retrieval loads from index_path when it exists; inject the
    # prebuilt store directly since we want a fixed, known corpus here.
    import agentkit.rag.tool as tool_module

    tool_module._store = store

    result = search_knowledge.run(query="QRS", top_k=1)

    assert "ecg-qrs/README.md" in result
    assert "Pan-Tompkins" in result
    assert "other.md" not in result


def test_search_knowledge_reports_empty_knowledge_base():
    client = FakeEmbedClient(vocab=[])
    configure_retrieval(client, embed_model="fake-embed", index_path=Path("does-not-exist.json"))

    result = search_knowledge.run(query="anything")

    assert "empty" in result.lower()

"""Builds a VectorStore by walking a set of root directories, chunking every
source/prose file found, and embedding the chunks in batches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .chunking import chunk_text
from .embed import DEFAULT_EMBED_MODEL, embed_texts
from .store import Chunk, VectorStore

# Extensions worth indexing as text; binaries, lockfiles, and build output are
# never useful retrieval targets.
DEFAULT_EXTENSIONS = {".md", ".txt", ".rst", ".py", ".ts", ".tsx", ".js", ".jsx", ".cpp", ".hpp", ".h", ".c"}

# Directories skipped regardless of root — dependency trees and VCS metadata,
# never source material worth retrieving.
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".next", "dist", "build", ".pytest_cache", "workspace"}


def iter_source_files(root: Path, extensions: set[str] = DEFAULT_EXTENSIONS) -> Iterable[Path]:
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in extensions:
            continue
        if SKIP_DIRS.intersection(path.parts):
            continue
        yield path


def build_index(
    client: Any,
    roots: Iterable[Path],
    *,
    model: str = DEFAULT_EMBED_MODEL,
    chunk_size: int = 800,
    overlap: int = 150,
    batch_size: int = 32,
) -> VectorStore:
    """Walk `roots`, chunk every source file found, embed in batches, and
    return a populated VectorStore (the caller decides whether/where to
    persist it — see `scripts/build_index.py`)."""
    store = VectorStore()
    pending_text: list[str] = []
    pending_source: list[str] = []

    def flush() -> None:
        if not pending_text:
            return
        vectors = embed_texts(client, model, pending_text)
        for text, source, vector in zip(pending_text, pending_source, vectors):
            store.add(Chunk(text=text, source=source, vector=vector))
        pending_text.clear()
        pending_source.clear()

    for root in roots:
        for file_path in iter_source_files(Path(root)):
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for piece in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
                pending_text.append(piece)
                pending_source.append(str(file_path))
                if len(pending_text) >= batch_size:
                    flush()

    flush()
    return store

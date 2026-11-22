"""Build (or rebuild) the RAG vector index from one or more directories.

Requires the embedding model to already be pulled:
    ollama pull nomic-embed-text

Usage:
    uv run python scripts/build_index.py ../ECG-Arrhythmia-Detection ../ecg-qrs
    uv run python scripts/build_index.py ..   # index every sibling project
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentkit.client import make_client  # noqa: E402
from agentkit.rag.embed import DEFAULT_EMBED_MODEL  # noqa: E402
from agentkit.rag.index import build_index  # noqa: E402
from agentkit.rag.tool import DEFAULT_INDEX_PATH  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path, help="Directories to index.")
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model (must already be pulled).")
    parser.add_argument("--out", type=Path, default=DEFAULT_INDEX_PATH, help="Where to save the index JSON.")
    args = parser.parse_args()

    client = make_client()
    store = build_index(client, args.roots, model=args.model)
    store.save(args.out)
    print(f"Indexed {len(store.chunks)} chunks from {len(args.roots)} root(s) -> {args.out}")


if __name__ == "__main__":
    main()

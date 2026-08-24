"""Ollama client construction — talks to a local `ollama serve` instance.

No API key, no account, no billing: this is a plain HTTP client to
http://localhost:11434 (or wherever `OLLAMA_HOST` points). Install Ollama
and pull a model before running anything here — see README.md.
"""

from __future__ import annotations

import os

from ollama import Client

DEFAULT_MODEL = "qwen2.5:7b"
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def make_client(host: str = DEFAULT_HOST) -> Client:
    return Client(host=host)

"""Minimal file-backed scratch memory, in the spirit of Anthropic's memory
tool: a plain text file the agent can append to and read back, so it can
carry notes across turns (or even across process runs) without them living
in the message history.
"""

from __future__ import annotations

from pathlib import Path

from .tool import tool
from .tools.files import WORKSPACE_DIR

MEMORY_FILE = WORKSPACE_DIR / "memory.md"


@tool
def remember(note: str) -> str:
    """Append a note to persistent memory, for context worth keeping across turns.

    Args:
        note: The note to save.
    """
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MEMORY_FILE.open("a", encoding="utf-8") as f:
        f.write(note.strip() + "\n")
    return "Saved."


@tool
def recall() -> str:
    """Read back everything saved to persistent memory so far."""
    if not MEMORY_FILE.exists():
        return "(memory is empty)"
    return MEMORY_FILE.read_text(encoding="utf-8")

"""File read/write tools, sandboxed to a single workspace directory.

`path` arrives as untrusted model output. Every path is resolved to its
canonical form and checked against the workspace root before touching disk —
without this, a prompt-injected ".." or an absolute path could read or write
anywhere the process has permissions.
"""

from __future__ import annotations

from pathlib import Path

from ..tool import tool

WORKSPACE_DIR = Path.cwd() / "workspace"


def _resolve(path: str) -> Path:
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    resolved = (WORKSPACE_DIR / path).resolve()
    if not resolved.is_relative_to(WORKSPACE_DIR.resolve()):
        raise ValueError(f"Path '{path}' escapes the workspace directory")
    return resolved


@tool
def read_file(path: str) -> str:
    """Read the contents of a text file in the workspace.

    Args:
        path: Path relative to the workspace directory, e.g. "notes.txt".
    """
    resolved = _resolve(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    return resolved.read_text(encoding="utf-8")


@tool(requires_approval=True)
def write_file(path: str, content: str) -> str:
    """Write text to a file in the workspace, creating or overwriting it.

    Args:
        path: Path relative to the workspace directory, e.g. "notes.txt".
        content: The text content to write.
    """
    resolved = _resolve(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path}"

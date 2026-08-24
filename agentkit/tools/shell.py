"""A shell tool — runs an arbitrary command and returns its output.

This is the highest-risk tool in the framework: it can do anything the
process's user can do. `requires_approval=True` is not optional here — the
agent loop refuses to run this tool without an explicit per-call approval
(see Agent._execute_tool_calls). Commands run with the workspace directory
as cwd, capped at a short timeout, with output truncated so a runaway
command can't flood the model's context.
"""

from __future__ import annotations

import subprocess

from ..tool import tool
from .files import WORKSPACE_DIR

_MAX_OUTPUT_CHARS = 4000
_TIMEOUT_SECONDS = 20


@tool(requires_approval=True)
def run_shell(command: str) -> str:
    """Run a shell command in the workspace directory and return its output.

    Args:
        command: The shell command to execute.
    """
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            command,
            shell=True,  # noqa: S602 - intentional: this tool's entire purpose is running shell commands
            cwd=WORKSPACE_DIR,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return f"Command timed out after {_TIMEOUT_SECONDS}s"

    output = (completed.stdout or "") + (completed.stderr or "")
    output = output[:_MAX_OUTPUT_CHARS]
    return f"exit code {completed.returncode}\n{output}"

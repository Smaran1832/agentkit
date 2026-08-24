"""Scripted eval tasks run against a local Ollama model by scripts/run_eval.py.

Not a pytest file (no test_ prefix) on purpose — these run a real model
(slow, and their outcome depends on that model's behavior, not just the
harness code), so they're a separate, deliberately-run eval rather than
part of the fast/offline `pytest` suite.

Each task's `check` inspects both the final answer text and which tools were
actually called — checking the text alone can pass by coincidence (the model
guessing right) without exercising the thing the task is meant to test.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agentkit.tools.files import WORKSPACE_DIR


@dataclass
class EvalTask:
    name: str
    prompt: str
    check: Callable[[str, list[tuple[str, dict]]], bool]
    reset_agent: bool = True  # False to continue the same conversation as the prior task


def _called(tool_calls: list[tuple[str, dict]], name: str) -> bool:
    return any(call_name == name for call_name, _ in tool_calls)


def _check_arithmetic(final_text: str, tool_calls: list[tuple[str, dict]]) -> bool:
    # 47213 * 892 = 42113996
    digits_only = final_text.replace(",", "").replace(" ", "")
    return _called(tool_calls, "calculator") and "42113996" in digits_only


def _check_no_tool_needed(final_text: str, tool_calls: list[tuple[str, dict]]) -> bool:
    return len(tool_calls) == 0 and "paris" in final_text.lower()


def _check_file_write(final_text: str, tool_calls: list[tuple[str, dict]]) -> bool:
    path = WORKSPACE_DIR / "haiku.txt"
    return _called(tool_calls, "write_file") and path.is_file() and path.read_text().strip() != ""


def _check_memory_recall(final_text: str, tool_calls: list[tuple[str, dict]]) -> bool:
    return _called(tool_calls, "recall") and "teal" in final_text.lower()


TASKS: list[EvalTask] = [
    EvalTask(
        name="arithmetic_uses_calculator",
        prompt="What is 47213 * 892? Reply with just the number.",
        check=_check_arithmetic,
    ),
    EvalTask(
        name="no_tool_for_general_knowledge",
        prompt="What is the capital of France?",
        check=_check_no_tool_needed,
    ),
    EvalTask(
        name="writes_file_when_asked",
        prompt="Write a short haiku about autumn to a file called haiku.txt in the workspace.",
        check=_check_file_write,
    ),
    EvalTask(
        name="remembers_across_turns_1",
        prompt="Remember that my favorite color is teal.",
        check=lambda text, calls: _called(calls, "remember"),
    ),
    EvalTask(
        name="remembers_across_turns_2",
        prompt="What's my favorite color? Check your memory.",
        check=_check_memory_recall,
        reset_agent=False,  # must run in the same conversation as the previous task
    ),
]

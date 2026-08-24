"""Run the scripted eval tasks against a local Ollama model and report pass/fail.

Usage: uv run python scripts/run_eval.py [--model qwen2.5:7b]

Free (runs locally against `ollama serve`), but the model's tool-calling
reliability isn't guaranteed the way a large hosted model's is — some
failures here are genuinely the model choosing wrong, not a bug. Tools that
would normally need human approval are auto-approved here since eval is
unattended — this harness is for evaluating tool-call correctness, not
exercising the approval gate itself (see test_agent_loop.py for that).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentkit.agent import Agent  # noqa: E402
from agentkit.client import DEFAULT_MODEL, make_client  # noqa: E402
from agentkit.memory import recall, remember  # noqa: E402
from agentkit.tool import ToolRegistry  # noqa: E402
from agentkit.tools import calculator, read_file, write_file  # noqa: E402
from agentkit.tools.files import WORKSPACE_DIR  # noqa: E402
from tests.eval_tasks import TASKS  # noqa: E402


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_many([calculator, read_file, write_file, remember, recall])
    return registry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    if WORKSPACE_DIR.exists():
        shutil.rmtree(WORKSPACE_DIR)

    client = make_client()
    agent = Agent(
        client=client,
        tools=build_registry(),
        system="You are a helpful agent with tools: calculator, file read/write, "
        "and persistent memory (remember/recall). Use tools when they'd be "
        "more reliable than reasoning alone.",
        model=args.model,
        approve=lambda name, inp: True,
    )

    results: list[tuple[str, bool]] = []
    for task in TASKS:
        if task.reset_agent:
            agent = Agent(
                client=client,
                tools=build_registry(),
                system=agent.system,
                model=args.model,
                approve=lambda name, inp: True,
            )

        tool_calls: list[tuple[str, dict]] = []
        final_text = ""
        for event in agent.run_streaming(task.prompt):
            if event[0] == "tool_call":
                tool_calls.append((event[1], event[2]))
            elif event[0] == "done":
                final_text = event[1]

        passed = task.check(final_text, tool_calls)
        results.append((task.name, passed))
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {task.name}")
        print(f"       tools called: {[c[0] for c in tool_calls]}")
        print(f"       final text:   {final_text[:150]!r}")

    total = len(results)
    passed_count = sum(1 for _, ok in results if ok)
    print(f"\n{passed_count}/{total} tasks passed")
    sys.exit(0 if passed_count == total else 1)


if __name__ == "__main__":
    main()

"""Interactive REPL for the agent: streams text live, prints tool calls as
they happen, and prompts for approval before running gated tools.

Requires a running local Ollama server with the target model pulled:
    ollama pull qwen2.5:7b
    uv run python -m agentkit.cli
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

from .agent import Agent
from .client import DEFAULT_MODEL, make_client
from .memory import recall, remember
from .rag import DEFAULT_EMBED_MODEL, configure_retrieval, search_knowledge
from .rag.tool import DEFAULT_INDEX_PATH
from .tool import ToolRegistry
from .tools import calculator, read_file, run_shell, write_file

SYSTEM_PROMPT = """You are a helpful agent with access to tools: a calculator, \
sandboxed file read/write, a shell, persistent memory (remember/recall), and \
search_knowledge over an indexed knowledge base. Use tools when they would \
give a more reliable answer than reasoning alone - arithmetic, file \
contents, running code, or facts that live in the indexed knowledge base \
rather than in your training data. Cite the source file when you answer \
from a search_knowledge result. Be concise."""


def build_registry(*, include_shell: bool) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_many([calculator, read_file, write_file, remember, recall, search_knowledge])
    if include_shell:
        registry.register(run_shell)
    return registry


def approval_prompt(name: str, tool_input: dict) -> bool:
    print(f"\n  [approval needed] {name}({tool_input})")
    answer = input("  run it? [y/N] ").strip().lower()
    return answer == "y"


def main() -> None:
    parser = argparse.ArgumentParser(description="agentkit REPL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag (must already be pulled).")
    parser.add_argument("--host", default=None, help="Ollama server URL (default: $OLLAMA_HOST or localhost:11434).")
    parser.add_argument(
        "--enable-shell",
        action="store_true",
        help="Register the run_shell tool (off by default - arbitrary command execution).",
    )
    parser.add_argument(
        "--embed-model",
        default=DEFAULT_EMBED_MODEL,
        help="Ollama embedding model for search_knowledge (must already be pulled).",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="RAG index file to load (build one with scripts/build_index.py).",
    )
    args = parser.parse_args()

    client_kwargs = {"host": args.host} if args.host else {}
    client = make_client(**client_kwargs)
    configure_retrieval(client, embed_model=args.embed_model, index_path=args.index_path)

    agent = Agent(
        client=client,
        tools=build_registry(include_shell=args.enable_shell),
        system=SYSTEM_PROMPT,
        model=args.model,
        approve=approval_prompt,
    )

    print(f"agentkit - model={args.model} (Ctrl+C to exit)\n")

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue

        try:
            for event in agent.run_streaming(user_input):
                kind = event[0]
                if kind == "text":
                    sys.stdout.write(event[1])
                    sys.stdout.flush()
                elif kind == "tool_call":
                    _, name, tool_input = event
                    print(f"\n  [tool] {name}({tool_input})")
                elif kind == "tool_result":
                    _, name, result, is_error = event
                    label = "error" if is_error else "result"
                    preview = result if len(result) <= 300 else result[:300] + "..."
                    print(f"  [{label}] {name} -> {preview}")
                elif kind == "done":
                    print()
        except Exception as exc:  # noqa: BLE001 - keep the REPL alive on connection errors etc.
            print(f"\n  [error] {type(exc).__name__}: {exc}")
            print("  Is `ollama serve` running and is the model pulled? (ollama list)")


if __name__ == "__main__":
    main()

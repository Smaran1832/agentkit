"""The agent loop: request -> tool_calls? -> execute -> tool results -> repeat.

Hand-written against Ollama's `/api/chat` wire format rather than an
abstraction library, so the mechanics stay visible:

- A response's `message` carries `tool_calls` (a list of
  `{"function": {"name": str, "arguments": dict}}`) when the model wants to
  call tools — arguments arrive as a parsed dict, not a JSON string.
- There's no `tool_call_id` concept (unlike OpenAI/Anthropic) — a tool result
  message is `{"role": "tool", "content": <text>, "tool_name": <name>}`, and
  identifies its call by name rather than by ID.
- Tool calls surface within the streamed chunks (not incrementally — a chunk
  either carries a content delta or a fully-formed tool_calls list), so
  `run_streaming` accumulates chunks the same way regardless of whether the
  turn ends in text or in a tool call.
- Ollama has no server-side tools, so there is no `pause_turn`-style
  resumption to handle — every tool call is one this process executes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from ollama import Client

from .client import DEFAULT_MODEL
from .tool import ToolRegistry

# Event tuples yielded by Agent.run_streaming, consumed by the CLI (or a test).
#   ("text", str)                              -- a chunk of assistant text
#   ("tool_call", str, dict)                   -- tool name + args, about to run
#   ("tool_result", str, str, bool)            -- tool name, result text, is_error
#     (a denied gated call is a tool_result with is_error=True)
#   ("done", str)                              -- final assistant text for the turn
StreamEvent = tuple[str, ...]

ApprovalCallback = Callable[[str, dict[str, Any]], bool]


def _default_approval(name: str, input_: dict[str, Any]) -> bool:
    """Fallback approval gate: deny by default. CLI/tests should override this."""
    return False


@dataclass
class Agent:
    client: Client
    tools: ToolRegistry
    system: str = ""
    model: str = DEFAULT_MODEL
    approve: ApprovalCallback = field(default=_default_approval)
    messages: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.system and not self.messages:
            self.messages.append({"role": "system", "content": self.system})

    def _chat_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "stream": True,
        }
        tools = self.tools.api_definitions()
        if tools:
            kwargs["tools"] = tools
        return kwargs

    def _execute_tool_calls(self, tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"]["arguments"]
            tool = self.tools.tools.get(name)
            if tool is not None and tool.requires_approval and not self.approve(name, args):
                results.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": "The user declined to approve this tool call.",
                        "is_error": True,
                    }
                )
                continue
            text, is_error = self.tools.dispatch(name, args)
            results.append({"role": "tool", "tool_name": name, "content": text, "is_error": is_error})
        return results

    def run(self, user_message: str) -> str:
        """Non-streaming convenience wrapper — drains run_streaming for its
        final text, so there is exactly one implementation of the loop."""
        final_text = ""
        for event in self.run_streaming(user_message):
            if event[0] == "done":
                final_text = event[1]
        return final_text

    def run_streaming(self, user_message: str) -> Iterator[StreamEvent]:
        """Streaming turn. Yields StreamEvent tuples; see module docstring."""
        self.messages.append({"role": "user", "content": user_message})

        while True:
            content_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []

            for chunk in self.client.chat(**self._chat_kwargs()):
                message = chunk["message"]
                if message.get("content"):
                    content_parts.append(message["content"])
                    yield ("text", message["content"])
                if message.get("tool_calls"):
                    tool_calls = list(message["tool_calls"])

            full_text = "".join(content_parts)
            assistant_message: dict[str, Any] = {"role": "assistant", "content": full_text}
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            self.messages.append(assistant_message)

            if not tool_calls:
                break

            for call in tool_calls:
                yield ("tool_call", call["function"]["name"], call["function"]["arguments"])

            results = self._execute_tool_calls(tool_calls)
            for result in results:
                yield ("tool_result", result["tool_name"], result["content"], result["is_error"])
            # `is_error` is our own bookkeeping for the yielded event, not part
            # of Ollama's tool-message schema — don't send it back as a field.
            self.messages.extend({k: v for k, v in r.items() if k != "is_error"} for r in results)

        yield ("done", full_text)

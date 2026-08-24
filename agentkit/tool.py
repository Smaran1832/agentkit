"""Tool abstraction: turns a plain Python function into an Ollama tool definition.

Ollama follows the OpenAI function-calling schema — a JSON Schema nested
under {"type": "function", "function": {...}} — which this module derives
automatically from a function's signature and Google-style docstring rather
than requiring you to hand-write it, similar in spirit to what LangChain's
`@tool` or the Anthropic SDK's beta `@beta_tool` do internally.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from typing import Any, Callable, get_args, get_origin, get_type_hints

_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}

_ARG_LINE_RE = re.compile(r"^\s*(\w+)\s*:\s*(.+)$")


def _json_type_for(annotation: Any) -> dict[str, Any]:
    """Map a Python type annotation to a JSON Schema property fragment."""
    origin = get_origin(annotation)

    # Optional[X] / X | None -> unwrap to X (required-ness is handled separately
    # via the function's default value, not via the type union).
    if origin is not None and str(origin) == "typing.Union":
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _json_type_for(args[0])

    if origin in (list, tuple):
        (item_type,) = (get_args(annotation) or (str,))[:1] or (str,)
        return {"type": "array", "items": _json_type_for(item_type)}

    json_type = _TYPE_MAP.get(annotation, "string")
    return {"type": json_type}


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (description, {param: description})."""
    if not doc:
        return "", {}

    lines = inspect.cleandoc(doc).splitlines()
    description_lines: list[str] = []
    param_docs: dict[str, str] = {}
    in_args = False

    for line in lines:
        stripped = line.strip()
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            continue
        if in_args:
            match = _ARG_LINE_RE.match(line)
            if match:
                param_docs[match.group(1)] = match.group(2).strip()
        elif stripped:
            description_lines.append(stripped)

    return " ".join(description_lines), param_docs


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    func: Callable[..., str]
    requires_approval: bool = False

    def to_api_schema(self) -> dict[str, Any]:
        # Ollama's /api/chat follows the OpenAI function-calling shape: the
        # schema is nested under {"type": "function", "function": {...}},
        # with the JSON Schema itself under "parameters" (not "input_schema").
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }

    def run(self, **kwargs: Any) -> str:
        return self.func(**kwargs)


def tool(func: Callable[..., str] | None = None, *, requires_approval: bool = False):
    """Decorator that turns a function into a `Tool`, deriving the JSON schema
    from its signature and the parameter list from its Google-style docstring.

    Usage:
        @tool
        def get_weather(location: str, unit: str = "celsius") -> str:
            '''Get current weather for a location.

            Args:
                location: City and state, e.g. "Paris, France".
                unit: "celsius" or "fahrenheit".
            '''
            ...

        @tool(requires_approval=True)
        def delete_file(path: str) -> str:
            '''Delete a file.

            Args:
                path: Path to the file to delete.
            '''
            ...
    """

    def decorator(fn: Callable[..., str]) -> Tool:
        signature = inspect.signature(fn)
        hints = get_type_hints(fn)
        description, param_docs = _parse_docstring(fn.__doc__)

        properties: dict[str, Any] = {}
        required: list[str] = []

        for name, param in signature.parameters.items():
            if name == "self":
                continue
            annotation = hints.get(name, str)
            schema = _json_type_for(annotation)
            if name in param_docs:
                schema["description"] = param_docs[name]
            properties[name] = schema
            if param.default is inspect.Parameter.empty:
                required.append(name)

        input_schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            input_schema["required"] = required

        return Tool(
            name=fn.__name__,
            description=description or fn.__name__,
            input_schema=input_schema,
            func=fn,
            requires_approval=requires_approval,
        )

    if func is not None:
        return decorator(func)
    return decorator


@dataclass
class ToolRegistry:
    """Holds a set of `Tool`s and dispatches tool calls to them.

    Unlike Claude, Ollama has no server-side/hosted tools — every tool a
    local model can call is a Python function you registered here.
    """

    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, t: Tool) -> None:
        self.tools[t.name] = t

    def register_many(self, ts: list[Tool]) -> None:
        for t in ts:
            self.register(t)

    def api_definitions(self) -> list[dict[str, Any]]:
        """Tool definitions for the `tools` param on `client.chat(...)`."""
        return [t.to_api_schema() for t in self.tools.values()]

    def dispatch(self, name: str, input_: dict[str, Any]) -> tuple[str, bool]:
        """Execute a registered tool. Returns (result_text, is_error).

        Exceptions are caught and turned into an error tool result rather
        than crashing the agent loop — a malformed or failing tool call is
        the model's problem to recover from, not the harness's.
        """
        t = self.tools.get(name)
        if t is None:
            return f"Unknown tool: {name}", True
        try:
            return str(t.run(**input_)), False
        except Exception as exc:  # noqa: BLE001 - deliberately broad: any tool failure becomes a tool_result
            return f"{type(exc).__name__}: {exc}", True

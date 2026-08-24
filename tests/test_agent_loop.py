"""Agent loop tests against a fake Ollama client - no local server, no
model download, no cost. `Agent.run_streaming` always calls
`client.chat(..., stream=True)`, so the fake only needs to produce an
iterable of chunk dicts shaped like Ollama's `/api/chat` stream.
"""

from agentkit.agent import Agent
from agentkit.tool import ToolRegistry, tool


def text_chunk(text: str) -> dict:
    return {"message": {"role": "assistant", "content": text}}


def tool_call_chunk(calls: list[dict]) -> dict:
    return {"message": {"role": "assistant", "content": "", "tool_calls": calls}}


def call(name: str, arguments: dict) -> dict:
    return {"function": {"name": name, "arguments": arguments}}


class FakeChat:
    """Each call to .chat() consumes the next scripted stream (a list of chunks)."""

    def __init__(self, streams: list[list[dict]]):
        self._streams = list(streams)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self._streams.pop(0))


class FakeClient:
    def __init__(self, streams: list[list[dict]]):
        self.chat = FakeChat(streams)


def test_run_plain_text_no_tools():
    client = FakeClient([[text_chunk("Hello!")]])
    agent = Agent(client=client, tools=ToolRegistry())

    result = agent.run("hi")

    assert result == "Hello!"
    assert len(client.chat.calls) == 1
    assert "tools" not in client.chat.calls[0]  # empty registry -> no tools param


def test_system_prompt_becomes_first_message():
    client = FakeClient([[text_chunk("hi")]])
    agent = Agent(client=client, tools=ToolRegistry(), system="Be terse.")

    assert agent.messages[0] == {"role": "system", "content": "Be terse."}


def test_run_executes_tool_and_returns_final_text():
    @tool
    def add(a: int, b: int) -> str:
        """Add two numbers.

        Args:
            a: First addend.
            b: Second addend.
        """
        return str(a + b)

    registry = ToolRegistry()
    registry.register(add)

    streams = [
        [tool_call_chunk([call("add", {"a": 2, "b": 3})])],
        [text_chunk("The answer is 5")],
    ]
    client = FakeClient(streams)
    agent = Agent(client=client, tools=registry)

    result = agent.run("what is 2+3?")

    assert result == "The answer is 5"
    assert len(client.chat.calls) == 2

    # history: user, assistant(tool_calls), tool(result)
    tool_result_message = agent.messages[2]
    assert tool_result_message == {"role": "tool", "tool_name": "add", "content": "5"}


def test_multiple_tool_calls_in_one_turn():
    @tool
    def double(n: int) -> str:
        """Double a number.

        Args:
            n: The number to double.
        """
        return str(n * 2)

    registry = ToolRegistry()
    registry.register(double)

    streams = [
        [tool_call_chunk([call("double", {"n": 2}), call("double", {"n": 5})])],
        [text_chunk("4 and 10")],
    ]
    client = FakeClient(streams)
    agent = Agent(client=client, tools=registry)

    result = agent.run("double 2 and 5")

    assert result == "4 and 10"
    tool_results = [m for m in agent.messages if m.get("role") == "tool"]
    assert {m["content"] for m in tool_results} == {"4", "10"}


def test_gated_tool_requires_approval_and_is_denied():
    @tool(requires_approval=True)
    def danger() -> str:
        """Do something dangerous."""
        return "boom"

    registry = ToolRegistry()
    registry.register(danger)

    streams = [
        [tool_call_chunk([call("danger", {})])],
        [text_chunk("ok, I won't")],
    ]
    client = FakeClient(streams)
    agent = Agent(client=client, tools=registry, approve=lambda name, inp: False)

    result = agent.run("do it")

    assert result == "ok, I won't"
    tool_result = next(m for m in agent.messages if m.get("role") == "tool")
    assert "declined" in tool_result["content"].lower()


def test_gated_tool_runs_when_approved():
    @tool(requires_approval=True)
    def danger() -> str:
        """Do something dangerous."""
        return "boom"

    registry = ToolRegistry()
    registry.register(danger)

    streams = [
        [tool_call_chunk([call("danger", {})])],
        [text_chunk("done")],
    ]
    client = FakeClient(streams)
    agent = Agent(client=client, tools=registry, approve=lambda name, inp: True)

    agent.run("do it")

    tool_result = next(m for m in agent.messages if m.get("role") == "tool")
    assert tool_result["content"] == "boom"


def test_streamed_text_chunks_are_concatenated():
    client = FakeClient([[text_chunk("Hel"), text_chunk("lo!")]])
    agent = Agent(client=client, tools=ToolRegistry())

    events = list(agent.run_streaming("hi"))

    text_events = [e[1] for e in events if e[0] == "text"]
    assert text_events == ["Hel", "lo!"]
    assert events[-1] == ("done", "Hello!")

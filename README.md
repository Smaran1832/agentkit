# agentkit

A tool-calling agent framework built from scratch on a **local, open-source model** via [Ollama](https://ollama.com) — no LangChain, no LlamaIndex, no API key, no billing. Everything runs on your own machine.

The point of this project is the orchestration layer itself: the request/tool-execute/loop cycle, streaming, and safety gating around tool execution, written out rather than imported. See `agentkit/tool.py` and `agentkit/agent.py` for the two pieces that would normally be a black box.

## Setup (one-time, free)

1. Install [Ollama](https://ollama.com/download) (Windows/macOS/Linux installer, no account needed).
2. Pull a model with solid tool-calling support:
   ```bash
   ollama pull qwen2.5:7b
   ```
   This is a ~4.7 GB download and comfortably fits a 6GB-VRAM GPU (or runs on CPU, just slower). Ollama starts a local server automatically (`http://localhost:11434`) — nothing else to configure.
3. ```bash
   uv sync
   uv run python -m agentkit.cli
   ```

That's it — no `ANTHROPIC_API_KEY`, no console.anthropic.com account, no per-token billing. Everything after step 2 runs offline.

## Architecture

```
agentkit/
├── tool.py      # @tool decorator: derives an OpenAI-style function-call schema from a
│                #   function's signature + Google-style docstring, no manual schema-writing
├── agent.py     # the loop itself: request -> tool_calls? -> execute -> tool results -> repeat
├── client.py    # Ollama client construction (plain HTTP to localhost:11434)
├── memory.py    # remember/recall — file-backed scratch memory across turns
├── cli.py       # streaming REPL with live tool-call visibility and an approval gate
├── tools/       # calculator, sandboxed file read/write, gated shell
└── rag/         # search_knowledge — chunking, Ollama embeddings, a hand-rolled
                 #   cosine-similarity vector store (see "Retrieval (RAG)" below)
```

### The tool abstraction (`tool.py`)

```python
@tool
def get_weather(location: str, unit: str = "celsius") -> str:
    """Get current weather for a location.

    Args:
        location: City and state, e.g. "Paris, France".
        unit: "celsius" or "fahrenheit".
    """
    ...
```

The decorator inspects the function's type hints (`inspect.signature` + `get_type_hints`) to build a JSON Schema, and parses the docstring's `Args:` block for per-parameter descriptions. Ollama follows the OpenAI function-calling convention, so the schema gets wrapped as `{"type": "function", "function": {"name", "description", "parameters"}}` before it goes on the wire — different nesting than Anthropic's flat `{"name", "description", "input_schema"}`, which is one of the concrete differences you hit swapping model providers. Parameters without a default become `required`. A `ToolRegistry` holds the resulting `Tool` objects and dispatches calls by name, catching exceptions and turning them into an error result instead of crashing the loop — a failing tool call is something the model should be able to recover from, not a harness-level failure.

Unlike Claude, Ollama has no server-side/hosted tools (no built-in web search) — every tool a local model can call is a plain Python function registered here.

### The agent loop (`agent.py`)

1. Send the conversation (plus tool definitions, if any) to `client.chat(..., stream=True)`.
2. Accumulate streamed chunks — a chunk carries either a content delta or a fully-formed `tool_calls` list (Ollama doesn't stream tool-call arguments token by token the way it streams text).
3. If the assembled message has `tool_calls`, execute every one of them and append the results, then loop back to step 1.
4. If not, the turn is done — return the accumulated text.

Ollama's tool-result message has no `tool_call_id` (unlike OpenAI/Anthropic) — a result is matched back to its call by `tool_name` instead: `{"role": "tool", "content": "...", "tool_name": "..."}`. There's also no `pause_turn`-style resumption to handle, because there's no server-side tool execution loop on Ollama's side — every call is one this process runs itself.

Both `run()` (returns just the final text) and `run_streaming()` (a generator yielding `("text" | "tool_call" | "tool_result" | "done", ...)` events) share one implementation — `run()` is a thin wrapper that drains the generator — so there's exactly one place the loop logic lives and exactly one place approval gating happens.

### Safety gate

Each `Tool` carries a `requires_approval` flag (on by default for `write_file` and `run_shell`; off for read-only/low-risk tools). Before running a gated tool, the agent loop calls an injectable `approve(name, input) -> bool` callback — the CLI wires this to a `y/n` prompt printed with the tool name and arguments. The model can *propose* a destructive action, but nothing runs until a human confirms it. `run_shell` is registered but disabled by default in the CLI (`--enable-shell` to turn it on) since it can execute arbitrary commands — the approval gate is the only thing standing between a prompt injection and code execution, so it's opt-in rather than a default.

File tools are sandboxed to a single `workspace/` directory: every path is resolved to its canonical form and checked against the workspace root before touching disk, rejecting `..` traversal or absolute paths that would escape it.

The calculator tool evaluates arithmetic via a restricted `ast` walk (only numeric literals and `+ - * / // % **`) rather than `eval()` — a prompt-injected expression can fail to parse, but it can't execute arbitrary code.

## Retrieval (RAG)

`search_knowledge` lets the agent answer from an indexed knowledge base instead of
relying on hardcoded context or training data — e.g. pointing it at your own
repos so it can answer "how does my QRS detector work" by actually retrieving
the relevant file instead of guessing.

No vector DB library: `agentkit/rag/` chunks text into overlapping character
windows (`chunking.py`), embeds each chunk via Ollama's `/api/embed`
(`embed.py`), and holds the result as a plain list of `(text, source, vector)`
in a hand-rolled cosine-similarity store (`store.py`) that's just JSON on
disk. At the scale of a few personal repos a linear scan is plenty fast, and
staying dependency-free keeps the retrieval mechanics as visible as the rest
of the project.

Build an index once, before chatting:

```bash
ollama pull nomic-embed-text               # ~274MB, embedding-only model
uv run python scripts/build_index.py ../ECG-Arrhythmia-Detection ../ecg-qrs
uv run python scripts/build_index.py ..    # or: index every sibling project
```

This writes `workspace/rag_index.json`. The CLI loads it automatically on
startup (`--index-path` to point elsewhere, `--embed-model` to use a
different embedding model) and registers `search_knowledge` alongside the
other tools — if no index has been built yet, the tool reports the knowledge
base is empty instead of erroring.

```bash
uv run python -m agentkit.cli
> how does my QRS detector handle noisy ECG signals?
```

## Running it

```bash
uv run python -m agentkit.cli                    # interactive REPL
uv run python -m agentkit.cli --enable-shell      # + the gated shell tool
uv run python -m agentkit.cli --model llama3.1    # any other pulled model
uv run pytest                                     # unit tests, mocked client, instant, free
uv run python scripts/run_eval.py                 # eval suite against your local model
uv run python scripts/build_index.py <dir> [...]   # (re)build the RAG index — see "Retrieval (RAG)"
```

## Eval harness

`tests/eval_tasks.py` defines a small set of scripted tasks with checkable success conditions — not just "did the text look plausible," but "was the right tool actually called and did it produce the right effect" (e.g. the arithmetic task checks both that `calculator` was invoked *and* that the correct product appears in the final answer; the file-write task checks the file actually exists on disk with non-empty content afterward). `scripts/run_eval.py` runs them against your local model and reports pass/fail with the actual tool-call trace. Small open models are noticeably less reliable at tool selection than a frontier hosted model — a failing task here is often genuine model behavior worth looking at, not a harness bug.

## Model

Defaults to `qwen2.5:7b` — one of the strongest open models at this size for tool calling, and a good fit for a machine with ~6GB of VRAM. `llama3.1:8b` and `llama3.2` are solid alternatives; `--model <tag>` switches at runtime (just `ollama pull` it first). Larger models (`qwen2.5:14b`, `llama3.1:70b` if you have the hardware) call tools more reliably — worth trying if you see the 7B model second-guessing itself or skipping a tool it should have used.

## What's different from a hosted-API version of this project

- **No cost, no account, fully offline** after the initial model pull — the tradeoff is tool-calling reliability, which scales with model size/quality more than with anything in this codebase.
- **No server-side tools.** Claude's hosted `web_search` has no Ollama equivalent; adding real web search here means wiring in a search API yourself (many have free tiers) as an ordinary `@tool`-decorated function.
- **No prompt caching, no adaptive "thinking"/effort control.** Those are hosted-API-specific cost/latency knobs with no analog in Ollama's wire format.
- **Different wire format entirely** — this is the OpenAI-style function-calling convention (`tool_calls` on the message, `tool_name`-matched results), not Anthropic's `tool_use`/`tool_result` content blocks.

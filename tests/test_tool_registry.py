from agentkit.tool import ToolRegistry, tool


def test_schema_generation_from_signature_and_docstring():
    @tool
    def get_weather(location: str, unit: str = "celsius") -> str:
        """Get current weather for a location.

        Args:
            location: City and state, e.g. "Paris, France".
            unit: "celsius" or "fahrenheit".
        """
        return f"{location}: sunny, 20 {unit}"

    assert get_weather.name == "get_weather"
    assert get_weather.description == "Get current weather for a location."
    schema = get_weather.input_schema
    assert schema["properties"]["location"] == {
        "type": "string",
        "description": 'City and state, e.g. "Paris, France".',
    }
    assert schema["properties"]["unit"]["type"] == "string"
    # `unit` has a default -> not required; `location` does not -> required
    assert schema["required"] == ["location"]


def test_schema_maps_int_and_bool_types():
    @tool
    def resize(width: int, height: int, keep_aspect: bool = True) -> str:
        """Resize something.

        Args:
            width: Target width.
            height: Target height.
            keep_aspect: Whether to preserve aspect ratio.
        """
        return "ok"

    props = resize.input_schema["properties"]
    assert props["width"]["type"] == "integer"
    assert props["height"]["type"] == "integer"
    assert props["keep_aspect"]["type"] == "boolean"
    assert resize.input_schema["required"] == ["width", "height"]


def test_tool_with_no_parameters():
    @tool
    def ping() -> str:
        """Return a fixed response."""
        return "pong"

    assert ping.input_schema["properties"] == {}
    assert "required" not in ping.input_schema


def test_registry_dispatch_success():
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

    text, is_error = registry.dispatch("add", {"a": 2, "b": 3})
    assert text == "5"
    assert is_error is False


def test_registry_dispatch_unknown_tool():
    registry = ToolRegistry()
    text, is_error = registry.dispatch("does_not_exist", {})
    assert is_error is True
    assert "does_not_exist" in text


def test_registry_dispatch_exception_becomes_tool_error():
    @tool
    def boom() -> str:
        """Always raise."""
        raise ValueError("kaboom")

    registry = ToolRegistry()
    registry.register(boom)

    text, is_error = registry.dispatch("boom", {})
    assert is_error is True
    assert "kaboom" in text


def test_registry_api_definitions_use_openai_function_shape():
    registry = ToolRegistry()

    @tool
    def noop() -> str:
        """Do nothing."""
        return "ok"

    registry.register(noop)

    [definition] = registry.api_definitions()
    assert definition["type"] == "function"
    assert definition["function"]["name"] == "noop"
    assert definition["function"]["description"] == "Do nothing."
    assert definition["function"]["parameters"] == {"type": "object", "properties": {}}

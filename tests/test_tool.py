"""Tests for tool schema generation and execution (no API key needed)."""

from nexus_agent import Tool, tool


# -- Fixtures --

def add(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a: First number.
        b: Second number.
    """
    return a + b


def greet(name: str, excited: bool = False) -> str:
    """Greet someone.

    :param name: The person's name.
    :param excited: Whether to use an exclamation mark.
    """
    end = "!" if excited else "."
    return f"Hello, {name}{end}"


# -- Schema tests --

class TestToolSchema:
    def test_basic_schema(self):
        t = Tool(add)
        schema = t.schema()
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["name"] == "add"
        assert "Add two numbers" in fn["description"]
        props = fn["parameters"]["properties"]
        assert props["a"]["type"] == "integer"
        assert props["b"]["type"] == "integer"
        assert set(fn["parameters"]["required"]) == {"a", "b"}

    def test_param_descriptions_google(self):
        t = Tool(add)
        props = t.schema()["function"]["parameters"]["properties"]
        assert props["a"]["description"] == "First number."
        assert props["b"]["description"] == "Second number."

    def test_param_descriptions_sphinx(self):
        t = Tool(greet)
        props = t.schema()["function"]["parameters"]["properties"]
        assert props["name"]["description"] == "The person's name."

    def test_optional_param_not_required(self):
        t = Tool(greet)
        required = t.schema()["function"]["parameters"]["required"]
        assert "name" in required
        assert "excited" not in required

    def test_custom_name(self):
        t = Tool(add, name="my_adder")
        assert t.schema()["function"]["name"] == "my_adder"

    def test_custom_description(self):
        t = Tool(add, description="Custom desc")
        assert t.schema()["function"]["description"] == "Custom desc"


# -- Execution tests --

class TestToolExecution:
    def test_execute_returns_string(self):
        t = Tool(greet)
        result = t.execute(name="Alice", excited=False)
        assert result == "Hello, Alice."

    def test_execute_json_serializes_non_string(self):
        t = Tool(add)
        result = t.execute(a=3, b=4)
        assert result == "7"

    def test_execute_coerces_types(self):
        t = Tool(add)
        result = t.execute(a="3", b="4")
        assert result == "7"


# -- Decorator tests --

class TestToolDecorator:
    def test_decorator_no_parens(self):
        @tool
        def my_func(x: str) -> str:
            """Do something."""
            return x

        assert isinstance(my_func, Tool)
        assert my_func.name == "my_func"

    def test_decorator_with_parens(self):
        @tool(name="custom_name")
        def my_func(x: str) -> str:
            """Do something."""
            return x

        assert isinstance(my_func, Tool)
        assert my_func.name == "custom_name"

    def test_decorator_execution(self):
        @tool
        def double(n: int) -> int:
            """Double a number.

            Args:
                n: The number.
            """
            return n * 2

        result = double.execute(n=5)
        assert result == "10"

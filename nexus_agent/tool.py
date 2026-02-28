from __future__ import annotations

import inspect
import json
import re
from typing import Any, Callable, get_type_hints

_PYTHON_TYPE_TO_JSON: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


def _parse_docstring_params(docstring: str | None) -> dict[str, str]:
    """Extract parameter descriptions from Google-style or Sphinx-style docstrings."""
    if not docstring:
        return {}
    descriptions: dict[str, str] = {}

    # Google style:  param_name: description
    # Match lines inside an "Args:" section
    google_section = re.search(r"Args:\s*\n((?:[ \t]+.+\n?)+)", docstring)
    if google_section:
        for m in re.finditer(
            r"[ \t]+(\w+)\s*(?:\(.*?\))?\s*:\s*(.+)", google_section.group(1)
        ):
            descriptions[m.group(1)] = m.group(2).strip()
        return descriptions

    # Sphinx style:  :param name: description
    for m in re.finditer(r":param\s+(\w+):\s*(.+)", docstring):
        descriptions[m.group(1)] = m.group(2).strip()
    return descriptions


class Tool:
    """Wraps a callable and auto-generates an OpenAI function-calling schema."""

    def __init__(self, func: Callable[..., Any], *, name: str | None = None, description: str | None = None):
        self.func = func
        self.name = name or func.__name__
        self.description = description or (func.__doc__ or "").split("\n")[0].strip() or self.name
        self._schema: dict[str, Any] | None = None

    # -- Schema generation ------------------------------------------------

    def schema(self) -> dict[str, Any]:
        """Return the OpenAI function tool schema."""
        if self._schema is not None:
            return self._schema

        sig = inspect.signature(self.func)
        hints = get_type_hints(self.func)
        param_docs = _parse_docstring_params(self.func.__doc__)

        properties: dict[str, Any] = {}
        required: list[str] = []

        for pname, param in sig.parameters.items():
            json_type = _PYTHON_TYPE_TO_JSON.get(hints.get(pname, str), "string")
            prop: dict[str, Any] = {"type": json_type}
            if pname in param_docs:
                prop["description"] = param_docs[pname]
            properties[pname] = prop
            if param.default is inspect.Parameter.empty:
                required.append(pname)

        self._schema = {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }
        return self._schema

    # -- Execution --------------------------------------------------------

    def execute(self, **kwargs: Any) -> str:
        """Call the wrapped function and return a string result."""
        # Coerce argument types from JSON strings to the expected Python types
        hints = get_type_hints(self.func)
        coerced: dict[str, Any] = {}
        for k, v in kwargs.items():
            expected = hints.get(k)
            if expected in (int, float, bool) and isinstance(v, str):
                v = expected(v)
            coerced[k] = v

        result = self.func(**coerced)
        if isinstance(result, str):
            return result
        return json.dumps(result)

    def __repr__(self) -> str:
        return f"Tool(name={self.name!r})"


def tool(_func: Callable[..., Any] | None = None, *, name: str | None = None, description: str | None = None):
    """Decorator to turn a function into a Tool.

    Works with and without parentheses::

        @tool
        def greet(name: str): ...

        @tool(name="my_greet")
        def greet(name: str): ...
    """
    def _wrap(fn: Callable[..., Any]) -> Tool:
        return Tool(fn, name=name, description=description)

    if _func is not None:
        # Called without parentheses: @tool
        return _wrap(_func)
    # Called with parentheses: @tool(...)
    return _wrap

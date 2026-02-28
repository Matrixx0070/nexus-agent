from __future__ import annotations

from typing import Any

import openai

from nexus_agent.types import Message, ToolCallRecord


class LLMClient:
    """Thin synchronous wrapper around the OpenAI Chat Completions API."""

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None):
        kwargs: dict[str, Any] = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self._client = openai.OpenAI(**kwargs)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str = "gpt-4o-mini",
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> Message:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["parallel_tool_calls"] = False

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0].message

        tool_calls = None
        if choice.tool_calls:
            tool_calls = [
                ToolCallRecord(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=tc.function.arguments,
                )
                for tc in choice.tool_calls
            ]

        return Message(
            role=choice.role,
            content=choice.content,
            tool_calls=tool_calls,
        )
